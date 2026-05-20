"""ChartCriticAgent：多模态视觉模型评图 + 不达标重制。

工作流程（针对每张图）：
1) 把 PNG 编 base64 喂给 vision 模型；
2) 模型返回评分（0-10）+ 评语 + 可选 hints（建议改 hbar / 改色 / 减小 top_n / 不显示标签等）；
3) 若分数低于 CRITIC_PASS_SCORE，根据 hints 微调参数后重渲染（最多 MAX_CHART_RETRIES 次）；
4) 把最终评分/评语写回 ChartSpec 的 critic_* 字段。

如果 vision 未配置，本 Agent 直接跳过（NO-OP）。

注意：图片之间串行调用并加少量间隔，避免触发免费额度的并发/QPS 限流。
"""
from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ..core.config import settings
from ..core.schemas import AnalysisContext, ChartSpec
from ..core.state import jobs
from ..core.vision import vision
from . import chart_builder as cb
from .base import BaseAgent
from .data_utils import smart_read


logger = logging.getLogger(__name__)


CRITIC_SYSTEM = """你是数据可视化美学与可读性的资深审稿人。
评估维度（每项 0-2 分，总分 0-10）：
1. 信息清晰：标题/坐标轴/单位是否明确
2. 视觉层次：主次是否分明、是否有视觉噪声
3. 色彩与对比：配色协调、对比适中、不刺眼
4. 标签拥挤：类目过多导致重叠/旋转太大需要扣分
5. 图类合适：图类型与数据是否匹配（占比可考虑 donut，多类目柱状改 hbar）"""

CRITIC_USER_TEMPLATE = """请审阅这张业务图表（标题：{title}，类型：{chart_type}）。
只输出严格 JSON：
{{
  "score": 0-10 的浮点数,
  "comment": "中文评语，不超过 80 字",
  "hints": {{
    "switch_to": "可选：line|multi_line|area|stacked_area|bar|hbar|grouped_bar|stacked_bar|pie|donut|scatter|box|heatmap",
    "top_n": 可选：建议的 Top-N（整数），
    "horizontal": 可选：true/false（是否改横向）
  }}
}}"""


class ChartCriticAgent(BaseAgent):
    name = "chart_critic"
    description = "多模态模型对每张图做美观/可读性评分，必要时重制。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        if not settings.ENABLE_CHART_CRITIC:
            await jobs.emit(ctx.job_id, self.name, "running", "已通过开关禁用图表评图，跳过")
            return ctx
        if not vision.available:
            await jobs.emit(
                ctx.job_id, self.name, "running",
                "未配置 Vision 模型（VISION_API_KEY/VISION_MODEL），跳过评图",
            )
            return ctx
        if not ctx.charts:
            return ctx

        df = self._load_df(ctx)
        out_dir = Path(settings.OUTPUT_DIR) / "charts" / ctx.job_id
        pass_score = float(settings.CRITIC_PASS_SCORE)
        max_retry = int(settings.MAX_CHART_RETRIES)

        reviewed: List[ChartSpec] = []
        for i, spec in enumerate(ctx.charts):
            try:
                spec = await self._review_one(ctx, spec, df, out_dir, pass_score, max_retry)
            except Exception as e:
                logger.warning("critic failed for %s: %s", spec.id, e)
                await jobs.emit(ctx.job_id, self.name, "running", f"{spec.id} 评图异常：{e}")
                # 失败时也保留默认评分占位
                spec.critic_score = spec.critic_score or 0.0
                spec.critic_comment = spec.critic_comment or f"评图失败：{str(e)[:80]}"
                spec.critic_accepted = False
            reviewed.append(spec)
            # 串行 + 间隔，避免免费额度的 QPS/并发限流（429）
            if i < len(ctx.charts) - 1:
                await asyncio.sleep(0.6)

        ctx.charts = reviewed
        avg = (sum((c.critic_score or 0) for c in ctx.charts) / max(1, len(ctx.charts))) if ctx.charts else 0.0
        accepted = sum(1 for c in ctx.charts if c.critic_accepted)
        await jobs.emit(
            ctx.job_id, self.name, "completed",
            f"已评图：{accepted}/{len(ctx.charts)} 通过，平均分 {avg:.1f}",
            data={"avg_score": round(avg, 2), "accepted": accepted, "total": len(ctx.charts)},
        )
        return ctx

    # -------------- single chart loop --------------

    async def _review_one(
        self,
        ctx: AnalysisContext,
        spec: ChartSpec,
        df: Optional[pd.DataFrame],
        out_dir: Path,
        pass_score: float,
        max_retry: int,
    ) -> ChartSpec:
        abs_path = Path(settings.OUTPUT_DIR) / spec.image_path
        if not abs_path.exists():
            return spec

        score, comment, hints = self._call_vision(spec, abs_path)
        spec.critic_score = score
        spec.critic_comment = comment
        spec.critic_accepted = score >= pass_score

        await jobs.emit(
            ctx.job_id, self.name, "running",
            f"{spec.id} {spec.chart_type} 评分 {score:.1f} {'✓' if spec.critic_accepted else '✗'}",
            data={"chart_id": spec.id, "score": score, "comment": comment[:120]},
        )

        if spec.critic_accepted or df is None or max_retry <= 0:
            return spec

        # 不达标重制
        retried = 0
        while not spec.critic_accepted and retried < max_retry:
            retried += 1
            new_spec = self._rerender_with_hints(spec, hints, df, out_dir)
            if not new_spec:
                break
            new_path = Path(settings.OUTPUT_DIR) / new_spec.image_path
            if not new_path.exists():
                break
            ns, nc, nh = self._call_vision(new_spec, new_path)
            new_spec.critic_score = ns
            new_spec.critic_comment = nc
            new_spec.critic_accepted = ns >= pass_score
            new_spec.critic_retries = retried
            await jobs.emit(
                ctx.job_id, self.name, "running",
                f"{new_spec.id} 重制[{retried}] {new_spec.chart_type} 评分 {ns:.1f} {'✓' if new_spec.critic_accepted else '✗'}",
            )
            if ns > (spec.critic_score or 0):
                spec = new_spec
                hints = nh
            else:
                break
        return spec

    # -------------- vision call --------------

    def _call_vision(self, spec: ChartSpec, abs_path: Path) -> Tuple[float, str, Dict[str, Any]]:
        prompt = CRITIC_USER_TEMPLATE.format(title=spec.title, chart_type=spec.chart_type)
        try:
            obj = vision.review_image_json(str(abs_path), prompt, system=CRITIC_SYSTEM, temperature=0.2)
        except Exception as e:
            logger.warning("vision review failed: %s", e)
            return (0.0, f"评图失败：{e}", {})
        score = float(obj.get("score") or 0)
        score = max(0.0, min(10.0, score))
        comment = str(obj.get("comment") or "")
        hints = obj.get("hints") or {}
        if not isinstance(hints, dict):
            hints = {}
        return score, comment, hints

    # -------------- re-render --------------

    def _rerender_with_hints(
        self,
        spec: ChartSpec,
        hints: Dict[str, Any],
        df: pd.DataFrame,
        out_dir: Path,
    ) -> Optional[ChartSpec]:
        new_type = (hints.get("switch_to") or spec.chart_type or "").lower()
        if new_type not in cb.RENDERERS:
            new_type = spec.chart_type
        top_n = int(hints.get("top_n") or 8)
        horizontal = bool(hints.get("horizontal") or False)

        # 从原图 spec 中尝试还原 X/Y/group：image_path 名形如 cN_<type>.png，无法直接拿到 X/Y。
        # 兜底：根据 dimension/title 反推
        x, y, group = self._guess_columns(spec, df)
        if not x or not y:
            return None

        idx_match = re.search(r"^c(\d+)", spec.id or "")
        idx = int(idx_match.group(1)) if idx_match else 1
        new_name = f"c{idx}_{new_type}_r{spec.critic_retries + 1}"
        try:
            if new_type in {"line", "area", "multi_line", "stacked_area"}:
                # 多系列时序：保留 group，long-format 聚合
                use_group = group if (new_type in {"multi_line", "stacked_area"} or
                                      (group and group in df.columns)) else None
                agg = self._aggregate_time(df, x, y, group=use_group)
                if new_type == "multi_line" or (new_type == "line" and use_group):
                    cb.line_chart(agg, x, y, group=use_group, title=spec.title,
                                  out_dir=out_dir, name=new_name)
                    new_type = "multi_line" if use_group else "line"
                elif new_type == "stacked_area" or (new_type == "area" and use_group):
                    cb.area_chart(agg, x, y, group=use_group, title=spec.title,
                                  out_dir=out_dir, name=new_name)
                    new_type = "stacked_area" if use_group else "area"
                elif new_type == "line":
                    cb.line_chart(agg, x, y, title=spec.title, out_dir=out_dir, name=new_name)
                else:
                    cb.area_chart(agg, x, y, title=spec.title, out_dir=out_dir, name=new_name)
            elif new_type == "bar":
                cb.bar_chart(df, x, y, title=spec.title, out_dir=out_dir, name=new_name, top_n=top_n, horizontal=horizontal)
            elif new_type == "hbar":
                cb.hbar_chart(df, x, y, title=spec.title, out_dir=out_dir, name=new_name, top_n=top_n)
            elif new_type == "donut":
                cb.donut_chart(df, x, y, title=spec.title, out_dir=out_dir, name=new_name, top_n=min(top_n, 8))
            elif new_type == "pie":
                cb.pie_chart(df, x, y, title=spec.title, out_dir=out_dir, name=new_name, top_n=min(top_n, 8))
            elif new_type == "heatmap" and group:
                cb.heatmap_chart(df, x, group, y, title=spec.title, out_dir=out_dir, name=new_name)
            elif new_type == "grouped_bar" and group:
                cb.grouped_bar(df, x, group, y, title=spec.title, out_dir=out_dir, name=new_name, top_n=top_n)
            elif new_type == "stacked_bar" and group:
                cb.stacked_bar(df, x, group, y, title=spec.title, out_dir=out_dir, name=new_name, top_n=top_n)
            elif new_type == "scatter":
                cb.scatter_chart(df, x, y, title=spec.title, out_dir=out_dir, name=new_name, group=group)
            elif new_type == "box":
                cb.box_chart(df, x, y, title=spec.title, out_dir=out_dir, name=new_name, top_n=top_n)
            else:
                # 兜底退回 bar
                cb.bar_chart(df, x, y, title=spec.title, out_dir=out_dir, name=new_name, top_n=top_n, horizontal=horizontal)
                new_type = "hbar" if horizontal else "bar"
        except Exception as e:
            logger.warning("re-render failed: %s", e)
            return None

        new_rel = str(Path("charts") / spec.image_path.split("/")[-2] / f"{new_name}.png")
        return ChartSpec(
            id=spec.id,
            title=spec.title,
            chart_type=new_type,
            description=spec.description,
            image_path=new_rel,
            dimension=spec.dimension,
            insight=spec.insight,
            related_finding_id=spec.related_finding_id,
            critic_retries=spec.critic_retries,
        )

    # -------------- helpers --------------

    def _load_df(self, ctx: AnalysisContext) -> Optional[pd.DataFrame]:
        if not ctx.data_path:
            return None
        full = Path(settings.UPLOAD_DIR) / ctx.data_path
        if not full.exists():
            return None
        return smart_read(full)

    def _guess_columns(self, spec: ChartSpec, df: pd.DataFrame):
        """根据 dimension/title 反推 X/Y/group。"""
        x = y = group = None
        dim = spec.dimension or ""
        # dimension 形如 "客群×渠道" 或 "客群"
        if "×" in dim or "x" in dim.lower():
            parts = re.split(r"[×x]", dim, maxsplit=1, flags=re.I)
            x = parts[0].strip() if parts else None
            group = parts[1].strip() if len(parts) > 1 else None
        else:
            x = dim or None
        # 反推 y 列：从 title 找，再不行用第一个数值列
        for c in df.columns:
            if c in (spec.title or ""):
                if pd.api.types.is_numeric_dtype(df[c]):
                    y = c
                    break
        if not y:
            num_cols = df.select_dtypes(include=["number"]).columns.tolist()
            y = num_cols[0] if num_cols else None
        # x 兜底：第一个分类列
        if x not in df.columns:
            for c in df.columns:
                if df[c].dtype == "object":
                    x = c
                    break
        if group and group not in df.columns:
            group = None
        return x, y, group

    def _aggregate_time(self, df: pd.DataFrame, time_col: str, value_col: str,
                        group: Optional[str] = None) -> pd.DataFrame:
        """与 ChartAgent._aggregate_time 保持一致；支持多系列 long-format。"""
        s = pd.to_datetime(df[time_col], errors="coerce")
        sub = df.assign(_dt=s).dropna(subset=["_dt"])
        if sub.empty:
            cols = [time_col, value_col] + ([group] if group else [])
            return df[cols].head(60).copy() if all(c in df.columns for c in cols) else df.head(0)
        span_days = (sub["_dt"].max() - sub["_dt"].min()).days
        if span_days >= 730:
            sub["_bucket"] = sub["_dt"].dt.to_period("Q").astype(str)
        elif span_days >= 90:
            sub["_bucket"] = sub["_dt"].dt.to_period("M").astype(str)
        elif span_days >= 14:
            sub["_bucket"] = sub["_dt"].dt.to_period("W").astype(str)
        else:
            sub["_bucket"] = sub["_dt"].dt.strftime("%Y-%m-%d")
        if group and group in sub.columns:
            agg = (sub.groupby(["_bucket", group], dropna=False)[value_col]
                      .mean().reset_index())
            agg.rename(columns={"_bucket": time_col}, inplace=True)
            return agg.dropna(subset=[group]).sort_values([time_col, group])
        agg = sub.groupby("_bucket")[value_col].mean().reset_index()
        agg.columns = [time_col, value_col]
        return agg.sort_values(time_col)

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {
            "avg_score": round(
                sum((c.critic_score or 0) for c in ctx.charts) / max(1, len(ctx.charts)), 2
            ),
            "accepted": sum(1 for c in ctx.charts if c.critic_accepted),
            "total": len(ctx.charts),
        }
