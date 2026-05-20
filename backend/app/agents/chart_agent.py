"""ChartAgent（LLM 规划版）：

策略：
1. 先用 DataAgent 给出的 data_summary（列名、dtype、样本、分布）作为输入；
2. 用 LLM 决策本次该出哪些图（类型、X、Y、分组、Top-N、说明、洞察提示），数量 3~6 张；
3. 渲染时根据 chart_type 调用 chart_builder 中对应的渲染器；
4. LLM 不可用或规划失败时，退化为旧的启发式（保证最低保底）。

支持的 chart_type 枚举与 chart_builder.RENDERERS 一致：
line / area / bar / hbar / grouped_bar / stacked_bar / pie / donut /
scatter / box / heatmap / radar
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..core.config import settings
from ..core.llm import llm
from ..core.schemas import AnalysisContext, ChartSpec
from ..core.state import jobs
from . import chart_builder as cb
from .base import BaseAgent
from .chart_request import resolve_requested_chart_count
from .data_utils import smart_read


logger = logging.getLogger(__name__)


_TIME_HINTS = ("date", "time", "日期", "月份", "月", "期", "year", "年", "周")
_DIM_PRIORITY = (
    "客群", "渠道", "产品", "区域", "省", "城市", "风险", "等级", "评级",
    "行业", "类型", "渠道商", "机构", "门店", "地区",
)
_VALUE_HINTS = (
    "金额", "余额", "笔数", "户数", "件数", "占比", "率", "amount", "count", "qty",
    "value", "balance", "rate", "ratio", "vol",
)


BASIC_SYSTEM_PROMPT = """你是数据可视化专家。

当前是「基础分析」模式：用户在对话框里只想要一份按需出图的结果，没有报告、没有 PPT。
你的任务：**严格按用户在对话历史中明确提出的图表需求出图，不多也不少**。

核心铁律：
1) 仔细阅读用户对话历史，识别用户**显式提到的每一张图**（编号①②③、"画两张图"、"按...绘制"等都是信号）。
2) **输出图表数量必须与用户诉求一致**：用户要 2 张就只出 2 张；要 1 张就只出 1 张；
   只有用户用"分析下"等模糊表述时，才可以根据数据合理产出 1~3 张关键图。
3) **严禁堆图**：不要"顺手再补充几张趋势/占比/箱线图"。基础模式不做覆盖性分析，多余的图反而干扰用户。
4) 每张图都必须能映射回用户原话的某条具体诉求，并在 `purpose` 中复述这条诉求。
5) 仍要遵守字段黑名单（id_blacklist），用户即便点名要 id 列也要换成最接近的业务列。
6) 选图原则：占比 → donut/pie；按时间变化 → line（带 group 时 multi_line）；按维度对比 → bar/hbar/grouped_bar。
"""


SYSTEM_PROMPT = """你是数据可视化专家，擅长信贷业务分析。

任务：根据数据概览（列名、类型、样本）和分析主题，**规划 10~14 张图表**，覆盖尽可能多的分析视角。
要求：
1) 每张图必须能从给定列中真实绘制，禁止虚构列；

2) **【信贷分析的核心：时序对比】**
   - 当数据同时具备「时间列 + 类别列（客群/产品/渠道/区域/评级 等）」时，**必须**出至少 2~3 张
     `multi_line`（多类别折线对比）或 `stacked_area`（堆叠面积）。
   - 给 `multi_line` / `stacked_area` 时，`x` 必须是时间列、`y` 是数值指标、`group` 必须是类别列。
   - 不同指标 × 不同分组（客群/产品/渠道）应分别成图，便于横向对比。
   - 单系列折线（不带 group 的 `line`）最多 1~2 张作为「整体大盘」补充。

3) 还需覆盖以下视角（每类至少 1 张）：
   - 维度分布（bar / hbar）：Top 排序、长尾
   - 维度交叉（grouped_bar / stacked_bar / heatmap）：分层对比
   - 结构占比（donut / pie）：集中度
   - 分布形态（box / scatter）：相关、离群
   - 多指标综合（radar）：综合画像

4) 灵活选择最合适的图类型，不要每次都一模一样；
5) 同一种 chart_type 不要重复 4 次以上；
6) 如名称很长或类目较多（>8），柱状图改为 hbar；
7) 占比类优先 donut（信息量比 pie 大），少数情况用 pie；
8) 强烈推荐至少 1 张 heatmap、1 张 scatter、1 张 box；
9) **必须输出 10~14 张**，不要少于 10 张。

可用 chart_type（含 4 个信贷专用图）：
line / multi_line / area / stacked_area / bar / hbar / grouped_bar / stacked_bar /
pie / donut / scatter / box / heatmap / radar /
ranking（Top-N 排名+风险色阶） / combo_bar_line（柱+线双轴，申请量+风险率） /
waterfall（变化分解/归因瀑布） / risk_gauge（风险仪表盘，单个指标）

特别提示：
- 若数据含 target_flag/target_rate（逾期/违约/风险标签），强烈建议出至少 1 张 ranking 和 1 张 risk_gauge；
- 若有频次列（申请次数/查询次数）+ 风险列，建议出 combo_bar_line；
- 若主题涉及"变化分解/归因"，建议出 waterfall。

只输出严格 JSON。"""


class ChartAgent(BaseAgent):
    name = "chart"
    description = "用 LLM 规划图表组合，再用 matplotlib 渲染（类型可灵活变通）。"

    def __init__(self) -> None:
        super().__init__()
        # 单次 run 内携带的数据字典（在 run() 入口被设置），供 _render_plan 在落库前润色文本
        self._ctx_data_dictionary: Dict[str, str] = {}

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        if not ctx.data_path:
            await jobs.emit(ctx.job_id, self.name, "running", "未上传数据，跳过图表")
            return ctx
        full = Path(settings.UPLOAD_DIR) / ctx.data_path
        if not full.exists():
            await jobs.emit(ctx.job_id, self.name, "failed", f"数据文件不存在：{full.name}")
            return ctx
        df = smart_read(full)
        if df is None or df.empty:
            await jobs.emit(ctx.job_id, self.name, "failed", "数据读取失败或为空")
            return ctx

        # 把 ctx 的数据字典暂存到实例上，供 _render_plan 在 ChartSpec 落库时润色文本
        self._ctx_data_dictionary = dict(ctx.data_dictionary or {})

        out_dir = Path(settings.OUTPUT_DIR) / "charts" / ctx.job_id

        # 取 data_summary 中由 DataAgent 推断的字段角色
        field_roles: Dict[str, List[str]] = {}
        if ctx.data_summary and isinstance(ctx.data_summary.get("field_roles"), dict):
            field_roles = ctx.data_summary["field_roles"]

        # 取 PlanAgent 的分析计划 —— 它是后面所有过滤/反思的依据
        plan_obj: Dict[str, Any] = ctx.analysis_plan or {}
        fc = plan_obj.get("field_classification") or {}
        id_blacklist = set((fc.get("id_blacklist") or []) + (fc.get("other_irrelevant") or []))
        plan_metrics = set(fc.get("metrics") or [])
        plan_dims = set(fc.get("dimensions") or [])
        plan_time = set(fc.get("time") or [])
        # 同时把 field_roles.id 也兜底加入黑名单（防 PlanAgent 失败漏掉）
        for c in (field_roles.get("id") or []):
            id_blacklist.add(c)
        self._id_blacklist = id_blacklist
        self._plan_obj = plan_obj

        is_basic = (ctx.analysis_mode or "deep").lower() == "basic"
        basic_limit = self._basic_chart_limit(ctx) if is_basic else None

        if is_basic:
            hard_limit = int(basic_limit or getattr(ctx, "requested_chart_count", None) or 3)
            ctx.requested_chart_count = hard_limit
            # 基础模式：只认 ChartIntentAgent 的意图；禁止用 Plan 里膨胀的 expected_charts 补图
            plans = self._plans_from_chart_intents(ctx)
            if len(plans) < hard_limit:
                need = hard_limit - len(plans)
                extra = self._charts_from_plan(plan_obj)[:need]
                seen = {(p.get("chart_type"), p.get("x"), p.get("y"), p.get("group")) for p in plans}
                for p in extra:
                    key = (p.get("chart_type"), p.get("x"), p.get("y"), p.get("group"))
                    if key not in seen:
                        plans.append(p)
                        seen.add(key)
            if not plans:
                await jobs.emit(
                    ctx.job_id, self.name, "running",
                    "基础模式：图表意图无法映射，产出 1 张兜底图；请检查字段名是否在数据集中。",
                )
                plans = self._heuristic_plans(df, field_roles=field_roles)[:1]
            plans = plans[:hard_limit]
            await jobs.emit(
                ctx.job_id, self.name, "running",
                f"基础模式：严格按用户诉求规划 {len(plans)}/{hard_limit} 张图（analysis_mode=basic）",
            )
        else:
            # 深度模式：保持原行为（10~14 张覆盖性 + 风险专项 + plan 合并）
            plans = await self._plan(ctx, df, field_roles=field_roles)
            if not plans:
                plans = self._heuristic_plans(df, field_roles=field_roles)
            elif len(plans) < 10:
                existing_keys = {(p.get("chart_type"), p.get("x"), p.get("y"), p.get("group")) for p in plans}
                for extra in self._heuristic_plans(df, field_roles=field_roles):
                    key = (extra.get("chart_type"), extra.get("x"), extra.get("y"), extra.get("group"))
                    if key in existing_keys:
                        continue
                    plans.append(extra)
                    existing_keys.add(key)
                    if len(plans) >= 12:
                        break

            for extra in self._risk_special_plans(df, field_roles, ctx):
                key = (extra.get("chart_type"), extra.get("x"), extra.get("y"), extra.get("group"))
                if key not in {(p.get("chart_type"), p.get("x"), p.get("y"), p.get("group")) for p in plans}:
                    plans.append(extra)

            for si in (plan_obj.get("sub_intents") or []):
                sid = si.get("id")
                for ch in si.get("expected_charts") or []:
                    ch = dict(ch)
                    ch.setdefault("answers_sub_intent", sid)
                    ch.setdefault("purpose", ch.get("purpose") or si.get("question"))
                    ch.setdefault("title", f"{sid}: {ch.get('purpose') or si.get('question') or ''}")
                    key = (ch.get("chart_type"), ch.get("x"), ch.get("y"), ch.get("group"))
                    if key not in {(p.get("chart_type"), p.get("x"), p.get("y"), p.get("group")) for p in plans}:
                        plans.append(ch)

        # 4) 硬过滤：剔除所有 x/y/group 命中 id_blacklist 的草案
        before_n = len(plans)
        plans = [p for p in plans
                 if not (
                     (p.get("x") and p.get("x") in id_blacklist) or
                     (p.get("y") and p.get("y") in id_blacklist) or
                     (p.get("group") and p.get("group") in id_blacklist)
                 )]
        dropped = before_n - len(plans)
        if dropped > 0:
            await jobs.emit(
                ctx.job_id, self.name, "running",
                f"分析计划生效：剔除 {dropped} 张涉及 ID/无关字段的图（黑名单：{ '、'.join(sorted(id_blacklist)) or '空' }）",
            )

        await jobs.emit(
            ctx.job_id, self.name, "running",
            f"图表规划完成：共 {len(plans)} 张",
            data={"plans": [{"type": p.get("chart_type"), "title": p.get("title")} for p in plans]},
        )

        charts: List[ChartSpec] = []
        for i, plan in enumerate(plans):
            try:
                spec = self._render_plan(df, plan, out_dir, ctx.job_id, idx=i + 1)
                if spec:
                    charts.append(spec)
            except Exception as e:
                logger.warning("chart render failed (%s): %s", plan.get("chart_type"), e)
                await jobs.emit(
                    ctx.job_id, self.name, "running",
                    f"图表渲染失败：{plan.get('chart_type')}（{e}）",
                )

        if is_basic:
            hard_limit = int(
                getattr(ctx, "requested_chart_count", None)
                or self._basic_chart_limit(ctx)
                or 3
            )
            if len(charts) > hard_limit:
                await jobs.emit(
                    ctx.job_id, self.name, "running",
                    f"基础模式：裁剪多余图表 {len(charts)} → {hard_limit} 张",
                )
            ctx.charts = charts[:hard_limit]
        else:
            ctx.charts = charts[:14]
        await jobs.emit(
            ctx.job_id, self.name, "completed",
            f"已生成 {len(ctx.charts)} 张图表",
            data={"chart_ids": [c.id for c in ctx.charts]},
        )
        return ctx

    # -------------- 从 PlanAgent 的 sub_intents 提取图（基础模式主路径） --------------

    def _charts_from_plan(self, plan_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
        """把 PlanAgent.sub_intents[*].expected_charts 转成 ChartAgent 的 plan 草案。

        基础模式下这是图表数量的唯一来源 —— 用户在对话里要 N 张就只出 N 张。
        """
        out: List[Dict[str, Any]] = []
        seen: set = set()
        for si in (plan_obj.get("sub_intents") or []):
            sid = si.get("id")
            question = si.get("question") or ""
            for ch in si.get("expected_charts") or []:
                if not isinstance(ch, dict):
                    continue
                ct = str(ch.get("chart_type") or "").strip().lower()
                if ct not in cb.RENDERERS:
                    continue
                x, y, group = ch.get("x"), ch.get("y"), ch.get("group")
                key = (ct, x, y, group)
                if key in seen:
                    continue
                seen.add(key)
                out.append({
                    "chart_type": ct,
                    "x": x,
                    "y": y,
                    "group": group,
                    "top_n": int(ch.get("top_n") or 10),
                    "title": ch.get("title") or (f"{sid}: {question}" if sid else question)[:30],
                    "description": ch.get("description") or question,
                    "answers_sub_intent": sid,
                    "purpose": ch.get("purpose") or question,
                })
        return out

    def _plans_from_chart_intents(self, ctx: AnalysisContext) -> List[Dict[str, Any]]:
        """ChartIntentAgent 产出的唯一绘图依据（基础模式）。"""
        out: List[Dict[str, Any]] = []
        for it in ctx.chart_intents or []:
            if not isinstance(it, dict):
                continue
            ct = str(it.get("chart_type") or "").strip().lower()
            if ct not in cb.RENDERERS:
                continue
            x, y = it.get("x"), it.get("y")
            if not x or not y:
                continue
            group = it.get("group")
            if group and group not in (ctx.data_summary or {}).get("columns", []):
                # columns 可能是 dict 列表
                cols = self._column_names_from_summary(ctx.data_summary)
                if group not in cols:
                    group = None
            out.append({
                "chart_type": ct,
                "x": x,
                "y": y,
                "group": group,
                "top_n": int(it.get("top_n") or 10),
                "title": str(it.get("title") or it.get("purpose") or "")[:30],
                "description": str(it.get("purpose") or it.get("user_request") or ""),
                "answers_sub_intent": it.get("id"),
                "purpose": it.get("purpose") or it.get("user_request"),
            })
        return out

    @staticmethod
    def _column_names_from_summary(ds: Optional[Dict[str, Any]]) -> List[str]:
        if not ds:
            return []
        cols = ds.get("columns") or []
        names: List[str] = []
        for c in cols:
            if isinstance(c, dict):
                n = c.get("name")
            else:
                n = str(c)
            if n:
                names.append(str(n))
        return names

    @staticmethod
    def _basic_chart_limit(ctx: AnalysisContext) -> Optional[int]:
        n = getattr(ctx, "requested_chart_count", None)
        if n is not None and n > 0:
            return int(n)
        return resolve_requested_chart_count(
            ctx.extra_instructions, ctx.conversation_history, ctx.topic,
        )

    @staticmethod
    def _cap_basic_plans(plans: List[Dict[str, Any]], limit: Optional[int]) -> List[Dict[str, Any]]:
        if not plans:
            return plans
        if limit is None or limit < 1:
            return plans[:3]
        if len(plans) > limit:
            return plans[:limit]
        return plans

    # -------------- LLM 规划 --------------

    async def _plan(self, ctx: AnalysisContext, df: pd.DataFrame,
                     field_roles: Optional[Dict[str, List[str]]] = None,
                     basic: bool = False) -> List[Dict[str, Any]]:
        if not llm.available:
            return []
        summary = self._compact_summary(df)
        roles_block = json.dumps(field_roles or {}, ensure_ascii=False)[:1200]
        # 数据字典（如有）：用于 title/description 用业务释义而非裸字段名
        dict_block = ""
        if ctx.data_dictionary:
            dd_items = [(k, v) for k, v in ctx.data_dictionary.items() if k in df.columns][:60]
            if dd_items:
                dict_block = ("[数据字典（列名→业务含义；title 与 description 必须用业务释义）]\n"
                               + "\n".join(f"- {k}: {v}" for k, v in dd_items) + "\n")
        # 用户对话历史：让 LLM 选图时呼应用户在对话框里提过的具体子任务
        from .prompt_utils import format_conversation_block
        convo_block = format_conversation_block(
            ctx.conversation_history,
            title="用户对话历史（必须把用户显式提出的子任务都对应到至少一张图）",
        )
        if convo_block:
            convo_block = convo_block + "\n"
        # 分析计划：PlanAgent 产物，是本阶段的"硬约束"
        plan_block = ""
        plan_obj = ctx.analysis_plan or {}
        if plan_obj:
            fc = plan_obj.get("field_classification") or {}
            sis = plan_obj.get("sub_intents") or []
            plan_block = (
                "[分析计划（必须严格遵循；任何使用 id_blacklist/other_irrelevant 字段的图都视为不合格）]\n"
                + json.dumps({
                    "intent_summary": plan_obj.get("intent_summary"),
                    "field_classification": fc,
                    "sub_intents": [{
                        "id": si.get("id"),
                        "question": si.get("question"),
                        "expected_charts": si.get("expected_charts") or [],
                    } for si in sis],
                }, ensure_ascii=False)[:3500] + "\n"
            )
        prompt = f"""[主题] {ctx.topic}
[受众] {ctx.audience or "管理层"}
[时间口径] {ctx.time_range or "未指定"}
{convo_block}{plan_block}[数据列说明] {json.dumps(summary, ensure_ascii=False)[:4500]}
[字段角色（DataAgent 推断）] {roles_block}
{dict_block}说明：roles 中 target_flag/target_rate=目标变量，entity=主体维度，time=时间，
      segment/frequency/amount/score 是可分析维度。优先用 target_* + entity + time 出多系列时序图。

请输出严格 JSON：
{{
  "charts": [
    {{
      "chart_type": "line|multi_line|area|stacked_area|bar|hbar|grouped_bar|stacked_bar|pie|donut|scatter|box|heatmap|radar|ranking|combo_bar_line|waterfall|risk_gauge",
      "x": "列名（必填）。时序图为时间列；分布/排序图为类别列；risk_gauge 可填指标列名",
      "y": "列名（必填，数值列；pie/donut 中代表用于求和的数值列；risk_gauge 中是指标列）",
      "group": "分组列。multi_line/stacked_area/grouped_bar/stacked_bar/heatmap 必填；combo_bar_line 中填线图的列名（如风险率列）",
      "top_n": 10,
      "title": "短标题（≤16 字）",
      "description": "一句话说明该图回答什么业务问题",
      "rationale": "为什么选这种图",
      "answers_sub_intent": "对应分析计划中的某个 sub_intent.id，如 S1；不属于任何 sub_intent 的图请勿生成",
      "purpose": "≤40 字：这张图能回答 sub_intent 的什么具体问题（=反思，回答不上来就别生成）"
    }}
  ]
}}
"""
        if basic:
            lim = self._basic_chart_limit(ctx)
            cap_hint = f"- **必须恰好输出 {lim} 张图**（用户已明确数量或编号条数）。\n" if lim else ""
            prompt += (
                "【基础分析模式 - 极严格】\n"
                + cap_hint
                + "- 严格按用户对话里**显式提到**的图表诉求出图；用户说几张就只出几张（多 1 张都不行）。\n"
                "- 若用户没明说具体数量，最多出 1~3 张能直接命中其问题的图。\n"
                "- 严禁补充覆盖性/趋势性/相关性/分布性等『用户没要求』的图。\n"
                "- 不输出 risk_gauge / waterfall / 多张冗余 line 图。\n"
            )
        else:
            prompt += (
                "要求：**必须输出 10~14 张**（少于 10 张视为不合格），不能用未列出的列名。\n"
                "信贷场景强烈建议至少包含：1 张 ranking、1 张 risk_gauge（如有 target_flag）。"
            )
        try:
            system_prompt = BASIC_SYSTEM_PROMPT if basic else SYSTEM_PROMPT
            obj = llm.chat_json(prompt, system=system_prompt, temperature=0.2 if basic else 0.4)
        except Exception as e:
            logger.warning("ChartAgent LLM plan failed: %s", e)
            return []

        max_out = 14
        if basic:
            max_out = self._basic_chart_limit(ctx) or 3

        plans: List[Dict[str, Any]] = []
        for raw in (obj.get("charts") or [])[:max_out]:
            if not isinstance(raw, dict):
                continue
            ct = str(raw.get("chart_type") or "").strip().lower()
            if ct not in cb.RENDERERS:
                continue
            x = raw.get("x")
            y = raw.get("y")
            if not x or not y:
                continue
            if x not in df.columns or y not in df.columns:
                continue
            group = raw.get("group")
            if group and group not in df.columns:
                group = None
            plans.append({
                "chart_type": ct,
                "x": x,
                "y": y,
                "group": group,
                "top_n": int(raw.get("top_n") or 10),
                "title": str(raw.get("title") or f"{x} × {y}")[:30],
                "description": str(raw.get("description") or ""),
                "rationale": str(raw.get("rationale") or ""),
            })
        return plans

    # -------------- 启发式兜底 --------------

    def _heuristic_plans(self, df: pd.DataFrame,
                         field_roles: Optional[Dict[str, List[str]]] = None) -> List[Dict[str, Any]]:
        """启发式兜底：力求产出 10+ 张多视角图表。

        - 优先使用 field_roles 中的 target_flag / entity / time / amount 等角色列；
        - 没有 field_roles 时退回老的关键词/方差启发式。
        """
        roles = field_roles or {}
        time_col = (roles.get("time") or [None])[0] or self._pick_time(df)
        numeric_cols = self._numeric_cols(df)
        cat_cols = self._cat_cols(df)
        # 主指标：优先 target_rate > target_flag > amount > frequency > 方差最大数值列
        value_col = (
            (roles.get("target_rate") or [None])[0]
            or (roles.get("target_flag") or [None])[0]
            or (roles.get("amount") or [None])[0]
            or (roles.get("frequency") or [None])[0]
            or self._pick_value(df, numeric_cols)
        )
        # 主维度：优先 entity
        prim = (roles.get("entity") or [None])[0] or self._pick_dim(cat_cols)
        sec = self._pick_dim([c for c in cat_cols if c != prim])
        third = self._pick_dim([c for c in cat_cols if c not in {prim, sec}])

        # 用于辅助生成的备选数值列（最多三个，按方差排序）
        value_alts: List[str] = []
        if numeric_cols:
            try:
                ranked = df[numeric_cols].var(numeric_only=True).sort_values(ascending=False)
                value_alts = [str(c) for c in ranked.index.tolist()]
            except Exception:
                value_alts = list(numeric_cols)
        # 把 value_col 排在最前
        if value_col and value_col in value_alts:
            value_alts.remove(value_col)
            value_alts.insert(0, value_col)

        plans: List[Dict[str, Any]] = []
        if not value_col and len(df) > 0:
            df["笔数"] = 1
            value_col = "笔数"
            if value_col not in value_alts:
                value_alts.insert(0, value_col)

        # 1) 时间趋势（信贷分析的核心视角）
        # 1a) 多类别时序对比 —— 信贷场景最重要：同一指标、不同客群/产品/渠道的时序对比
        if time_col and value_col and prim:
            plans.append({"chart_type": "multi_line", "x": time_col, "y": value_col, "group": prim,
                          "top_n": 8,
                          "title": f"{prim} {value_col} 时序对比",
                          "description": f"按 {time_col} 比较各 {prim} 的 {value_col} 演变"})
            plans.append({"chart_type": "stacked_area", "x": time_col, "y": value_col, "group": prim,
                          "top_n": 6,
                          "title": f"{prim} {value_col} 堆叠演变",
                          "description": f"按 {time_col} 看各 {prim} {value_col} 的总量与结构演变"})
        if time_col and value_col and sec and sec != prim:
            plans.append({"chart_type": "multi_line", "x": time_col, "y": value_col, "group": sec,
                          "top_n": 8,
                          "title": f"{sec} {value_col} 时序对比",
                          "description": f"按 {time_col} 比较各 {sec} 的 {value_col} 演变"})
        # 1b) 全量单系列趋势（总盘）
        if time_col and value_col:
            plans.append({"chart_type": "line", "x": time_col, "y": value_col,
                          "title": f"{value_col} 整体趋势",
                          "description": f"按 {time_col} 展示 {value_col} 全量趋势"})
            plans.append({"chart_type": "area", "x": time_col, "y": value_col,
                          "title": f"{value_col} 累积演变",
                          "description": f"按 {time_col} 看 {value_col} 累积变化"})
        # 1c) 不同指标的时序（多个数值列）
        if time_col:
            for v in value_alts[1:3]:
                plan = {"chart_type": "line", "x": time_col, "y": v,
                        "title": f"{v} 时间趋势",
                        "description": f"按 {time_col} 展示 {v} 趋势"}
                # 如果有主维度，自动升级为多系列对比
                if prim:
                    plan = {"chart_type": "multi_line", "x": time_col, "y": v, "group": prim,
                            "top_n": 8,
                            "title": f"{prim} {v} 时序对比",
                            "description": f"按 {time_col} 比较各 {prim} 的 {v} 演变"}
                plans.append(plan)

        # 2) 维度分布：bar / hbar
        if prim and value_col:
            plans.append({"chart_type": "bar", "x": prim, "y": value_col, "top_n": 10,
                          "title": f"{prim} Top10",
                          "description": f"{prim} 维度 {value_col} 头部分布"})
        if sec and value_col:
            plans.append({"chart_type": "hbar", "x": sec, "y": value_col, "top_n": 10,
                          "title": f"{sec} 排名",
                          "description": f"{sec} 维度 {value_col} 排序"})
        if third and value_col:
            plans.append({"chart_type": "bar", "x": third, "y": value_col, "top_n": 10,
                          "title": f"{third} Top10",
                          "description": f"{third} 维度 {value_col} 头部分布"})

        # 3) 维度交叉：heatmap / grouped_bar / stacked_bar
        if prim and sec and value_col:
            plans.append({"chart_type": "heatmap", "x": prim, "y": value_col, "group": sec,
                          "title": f"{prim} × {sec} 热力",
                          "description": f"两个维度的 {value_col} 强度交叉"})
            plans.append({"chart_type": "grouped_bar", "x": prim, "y": value_col, "group": sec,
                          "top_n": 8,
                          "title": f"{prim} × {sec} 分组对比",
                          "description": f"按 {sec} 分组对比 {prim} 的 {value_col}"})
            plans.append({"chart_type": "stacked_bar", "x": prim, "y": value_col, "group": sec,
                          "top_n": 8,
                          "title": f"{prim} × {sec} 堆叠",
                          "description": f"{prim} 内 {sec} 的结构构成"})

        # 4) 结构占比：donut / pie
        if prim and value_col:
            plans.append({"chart_type": "donut", "x": prim, "y": value_col,
                          "title": f"{prim} 结构占比",
                          "description": f"{prim} 维度的结构集中度"})
        if sec and value_col:
            plans.append({"chart_type": "pie", "x": sec, "y": value_col,
                          "title": f"{sec} 占比",
                          "description": f"{sec} 维度的占比分布"})

        # 5) 分布形态：box / scatter
        if prim and value_col:
            plans.append({"chart_type": "box", "x": prim, "y": value_col,
                          "title": f"{prim} 分布盒须",
                          "description": f"{prim} 各组 {value_col} 离散与离群"})
        if len(value_alts) >= 2:
            plans.append({"chart_type": "scatter", "x": value_alts[0], "y": value_alts[1],
                          "group": prim,
                          "title": f"{value_alts[0]} ↔ {value_alts[1]}",
                          "description": f"{value_alts[0]} 与 {value_alts[1]} 的相关性"})

        # 6) 多指标综合：radar
        if prim and value_col:
            plans.append({"chart_type": "radar", "x": prim, "y": value_col,
                          "title": f"{prim} 综合画像",
                          "description": f"以 {value_col} 为指标的 {prim} 综合画像"})

        # 限制最多 14 条候选
        return plans[:14]

    # -------------- 渲染分发 --------------

    def _render_plan(self, df: pd.DataFrame, plan: Dict[str, Any],
                     out_dir: Path, job_id: str, idx: int) -> Optional[ChartSpec]:
        ct = plan["chart_type"]
        # risk_gauge / waterfall 这类"单指标 / 自带数据"图不要求 df 列名；其它图仍要 x/y
        x = plan.get("x")
        y = plan.get("y")
        group = plan.get("group")
        top_n = int(plan.get("top_n") or 10)
        title = plan.get("title") or (f"{x} × {y}" if x and y else (plan.get("title") or "图表"))
        name = f"c{idx}_{ct}"
        rel = str(Path("charts") / job_id / f"{name}.png")

        # 对绝大多数图：x/y 必须是 df 列（risk_gauge/waterfall 例外）
        if ct not in {"risk_gauge", "waterfall"}:
            if not x or not y:
                return None
            if x not in df.columns or y not in df.columns:
                return None

        # 黑名单二次防御：任何被 plan 标为 id/无关 的字段都禁止参与作图
        bl = getattr(self, "_id_blacklist", None) or set()
        if bl:
            for col in (x, y, group):
                if col and col in bl:
                    logger.info("chart skipped: column %r in id_blacklist (chart_type=%s)", col, ct)
                    return None

        # 先准备 y_calc（口径），渲染时直接传给 builder 当 subtitle / ylabel
        dd = (self._ctx_data_dictionary or {})
        y_calc: Dict[str, Any] = {}

        # 不同图类型的数据准备
        if ct in {"line", "area", "multi_line", "stacked_area"}:
            # multi_line / stacked_area 强制要求 group；line / area 若给了 group 自动多系列
            need_group = ct in {"multi_line", "stacked_area"}
            use_group = group if (group and group in df.columns) else None
            if need_group and not use_group:
                # 启发式回退：找一个有效的分组列
                use_group = self._pick_dim([c for c in self._cat_cols(df) if c != x])
                if not use_group:
                    return None
            agg_kind = "mean" if self._is_rate_metric(y) else "sum"
            agg_df = self._aggregate_time(df, x, y, group=use_group, agg=agg_kind)
            if agg_df is None or agg_df.empty:
                return None

            grain_code, grain_label = self._infer_time_grain(df, x)
            y_calc = self._make_y_calc(chart_type=ct, df=df, x=x, y=y,
                                       group=use_group, agg=agg_kind,
                                       time_grain=grain_code, dd=dd)
            sub = y_calc["text"]
            ylab = y_calc.get("metric_label") or y
            # 时间桶字段名要显式标注，避免读者把"2024-03"误当成日数据
            xlab = f"{self._label_of(x, dd)}（{grain_label}）" if grain_label else self._label_of(x, dd)

            if ct == "multi_line" or (ct == "line" and use_group):
                cb.line_chart(agg_df, x, y, group=use_group, title=title,
                              out_dir=out_dir, name=name,
                              ylabel=ylab, xlabel=xlab, subtitle=sub)
            elif ct == "stacked_area" or (ct == "area" and use_group):
                cb.area_chart(agg_df, x, y, group=use_group, title=title,
                              out_dir=out_dir, name=name,
                              ylabel=ylab, xlabel=xlab, subtitle=sub)
            elif ct == "line":
                cb.line_chart(agg_df, x, y, title=title, out_dir=out_dir, name=name,
                              ylabel=ylab, xlabel=xlab, subtitle=sub)
            else:  # area 单系列
                cb.area_chart(agg_df, x, y, title=title, out_dir=out_dir, name=name,
                              ylabel=ylab, xlabel=xlab, subtitle=sub)

            if use_group:
                insight = self._multi_trend_insight(agg_df, x, y, use_group)
                dim = f"时间×{use_group}"
                if ct == "line":
                    ct = "multi_line"
                elif ct == "area":
                    ct = "stacked_area"
            else:
                insight = self._trend_insight(agg_df, y)
                dim = "时间趋势"
        elif ct == "bar":
            y_calc = self._make_y_calc(chart_type="bar", df=df, x=x, y=y, group=None,
                                       agg="sum", dd=dd)
            cb.bar_chart(df, x, y, title=title, out_dir=out_dir, name=name, top_n=top_n,
                         ylabel=self._label_of(y, dd), xlabel=self._label_of(x, dd),
                         subtitle=y_calc["text"])
            insight = self._bar_insight(df, x, y)
            dim = x
        elif ct == "hbar":
            y_calc = self._make_y_calc(chart_type="hbar", df=df, x=x, y=y, group=None,
                                       agg="sum", dd=dd)
            cb.hbar_chart(df, x, y, title=title, out_dir=out_dir, name=name, top_n=top_n,
                          ylabel=self._label_of(x, dd), xlabel=self._label_of(y, dd),
                          subtitle=y_calc["text"])
            insight = self._bar_insight(df, x, y)
            dim = x
        elif ct == "grouped_bar":
            if not group:
                return None
            y_calc = self._make_y_calc(chart_type="grouped_bar", df=df, x=x, y=y,
                                       group=group, agg="sum", dd=dd)
            cb.grouped_bar(df, x, group, y, title=title, out_dir=out_dir, name=name, top_n=top_n,
                           ylabel=self._label_of(y, dd), xlabel=self._label_of(x, dd),
                           subtitle=y_calc["text"])
            insight = self._cross_insight(df, x, group, y)
            dim = f"{x}×{group}"
        elif ct == "stacked_bar":
            if not group:
                return None
            y_calc = self._make_y_calc(chart_type="stacked_bar", df=df, x=x, y=y,
                                       group=group, agg="sum", dd=dd)
            cb.stacked_bar(df, x, group, y, title=title, out_dir=out_dir, name=name, top_n=top_n,
                           ylabel=self._label_of(y, dd), xlabel=self._label_of(x, dd),
                           subtitle=y_calc["text"])
            insight = self._cross_insight(df, x, group, y)
            dim = f"{x}×{group}"
        elif ct == "pie":
            y_calc = self._make_y_calc(chart_type="pie", df=df, x=x, y=y, group=None,
                                       agg="share", dd=dd)
            cb.pie_chart(df, x, y, title=title, out_dir=out_dir, name=name, top_n=min(top_n, 8))
            insight = self._pie_insight(df, x, y)
            dim = x
        elif ct == "donut":
            y_calc = self._make_y_calc(chart_type="donut", df=df, x=x, y=y, group=None,
                                       agg="share", dd=dd)
            cb.donut_chart(df, x, y, title=title, out_dir=out_dir, name=name, top_n=min(top_n, 8))
            insight = self._pie_insight(df, x, y)
            dim = x
        elif ct == "scatter":
            y_calc = self._make_y_calc(chart_type="scatter", df=df, x=x, y=y,
                                       group=group, agg=None, dd=dd)
            cb.scatter_chart(df, x, y, title=title, out_dir=out_dir, name=name, group=group)
            insight = self._scatter_insight(df, x, y)
            dim = f"{x}↔{y}"
        elif ct == "box":
            y_calc = self._make_y_calc(chart_type="box", df=df, x=x, y=y, group=None,
                                       agg=None, dd=dd)
            cb.box_chart(df, x, y, title=title, out_dir=out_dir, name=name, top_n=top_n)
            insight = f"按 {x} 看 {y} 的分布与离群"
            dim = x
        elif ct == "heatmap":
            heat_group = group or self._pick_dim([c for c in self._cat_cols(df) if c != x]) or x
            y_calc = self._make_y_calc(chart_type="heatmap", df=df, x=x, y=y,
                                       group=heat_group, agg="sum", dd=dd)
            cb.heatmap_chart(df, x, heat_group, y, title=title, out_dir=out_dir, name=name,
                             ylabel=self._label_of(x, dd), xlabel=self._label_of(heat_group, dd),
                             subtitle=y_calc["text"])
            insight = self._cross_insight(df, x, heat_group, y)
            dim = f"{x}×{heat_group}"
        elif ct == "radar":
            metrics = self._radar_metrics(df, x, y)
            if not metrics:
                return None
            cb.radar_chart(metrics, title=title, out_dir=out_dir, name=name)
            insight = "多指标综合对比"
            dim = x
        # ── 信贷专用 ────────────────────────────────────────────
        elif ct == "ranking":
            is_rate = self._is_rate_metric(y)
            y_calc = self._make_y_calc(chart_type="ranking", df=df, x=x, y=y, group=None,
                                       agg=("mean" if is_rate else "sum"), dd=dd)
            cb.ranking_chart(df, x, y, title=title, out_dir=out_dir, name=name,
                              top_n=top_n, is_rate=is_rate, color_by_value=True)
            insight = self._bar_insight(df, x, y)
            dim = x
        elif ct == "combo_bar_line":
            line_y = plan.get("group") or plan.get("line_y")
            if not line_y or line_y not in df.columns:
                return None
            y_calc = self._make_y_calc(chart_type="combo_bar_line", df=df, x=x, y=y,
                                       group=None, agg="sum", dd=dd,
                                       extra={"line_y": line_y})
            cb.combo_bar_line(df, x, bar_y=y, line_y=line_y, title=title,
                               out_dir=out_dir, name=name,
                               bar_label=self._label_of(y, dd) or y,
                               line_label=self._label_of(line_y, dd) or line_y,
                               line_is_rate=self._is_rate_metric(line_y), top_n=top_n)
            insight = f"按 {x} 看 {y}（柱）与 {line_y}（线）的同期对比"
            dim = f"{x}（{y}+{line_y}）"
        elif ct == "waterfall":
            items = plan.get("items") or self._waterfall_items_from_df(df, x, y)
            if not items:
                return None
            y_calc = self._make_y_calc(chart_type="waterfall", df=df, x=x, y=y, group=None,
                                       agg=None, dd=dd)
            cb.waterfall_chart(items, title=title, out_dir=out_dir, name=name)
            insight = "变化分解：从基线到结果的逐级拆解"
            dim = "归因分解"
        elif ct == "risk_gauge":
            value = plan.get("value")
            if value is None and y and y in df.columns:
                try:
                    series = pd.to_numeric(df[y], errors="coerce").dropna()
                    if series.empty:
                        return None
                    value = float(series.mean())
                except Exception:
                    return None
            if value is None:
                return None
            try:
                value = float(value)
            except Exception:
                return None
            if not np.isfinite(value):
                return None
            label_y = self._label_of(y, dd) or plan.get("title") or "指标"
            y_calc = self._make_y_calc(chart_type="risk_gauge", df=df, x=x, y=y, group=None,
                                       agg=("mean" if self._is_rate_metric(y or "") else None),
                                       dd=dd)
            cb.risk_gauge_chart(value, title=title, out_dir=out_dir, name=name,
                                 subtitle=plan.get("subtitle") or label_y)
            insight = (f"{label_y} 当前值 {value*100:.2f}%（量表显示风险等级）"
                       if value <= 1 else f"{label_y} 当前值 {value:,.2f}")
            dim = "风险水平"
        else:
            return None

        # 标题后追加口径简要后缀（让标题本身也带"月度均值"等信息）
        title_suffix = ""
        if y_calc:
            grain_label = y_calc.get("time_grain_label") or ""
            agg_label = y_calc.get("agg_label") or ""
            metric_label = y_calc.get("metric_label") or ""
            if grain_label and agg_label:
                title_suffix = f" · {grain_label}{agg_label}"
            elif agg_label and ct in {"bar", "hbar", "grouped_bar", "stacked_bar", "heatmap", "ranking"}:
                title_suffix = f" · {agg_label}"
        title_final = title if title_suffix in title else (title + title_suffix)

        # 数据字典润色
        title2 = self._apply_dict_to_text(title_final, dd)
        desc_in = plan.get("description") or ""
        # 若 description 为空或没说清 y 含义，把 y_calc.text 接进去
        if y_calc.get("text") and y_calc["text"] not in desc_in:
            desc_in = (desc_in + ("｜" if desc_in else "") + f"📊 {y_calc['text']}").strip()
        desc2 = self._apply_dict_to_text(desc_in, dd)
        insight2 = self._apply_dict_to_text(insight, dd)
        dim2 = self._apply_dict_to_text(dim, dd)
        return ChartSpec(
            id=f"c{idx}",
            title=title2,
            chart_type=ct,
            description=desc2,
            image_path=rel,
            dimension=dim2,
            insight=insight2,
            y_calc=y_calc or None,
            answers_sub_intent=plan.get("answers_sub_intent"),
            purpose=plan.get("purpose"),
        )

    # ── y 轴口径生成 ──────────────────────────────────────────
    @staticmethod
    def _infer_time_grain(df: pd.DataFrame, time_col: str) -> tuple:
        """返回 (grain_code, grain_label)。grain_code in {D,W,M,Q}。"""
        try:
            s = pd.to_datetime(df[time_col], errors="coerce").dropna()
        except Exception:
            return ("D", "日度")
        if s.empty:
            return ("D", "日度")
        span = (s.max() - s.min()).days
        if span >= 730:
            return ("Q", "季度")
        if span >= 90:
            return ("M", "月度")
        if span >= 14:
            return ("W", "周度")
        return ("D", "日度")

    @staticmethod
    def _label_of(col: Optional[str], dd: Dict[str, str]) -> str:
        """字段名 -> 「释义（字段名）」 / 仅字段名 / 空。"""
        if not col:
            return ""
        desc = (dd or {}).get(col)
        return f"{desc}（{col}）" if desc else str(col)

    def _make_y_calc(self, *, chart_type: str, df: pd.DataFrame,
                     x: Optional[str], y: Optional[str], group: Optional[str],
                     agg: Optional[str], time_grain: Optional[str] = None,
                     extra: Optional[Dict[str, Any]] = None,
                     dd: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """统一生成"y 轴口径"结构。"""
        dd = dd or {}
        y_label = self._label_of(y, dd) if y else ""
        g_label = self._label_of(group, dd) if group else ""
        x_label = self._label_of(x, dd) if x else ""

        agg_label_map = {"mean": "均值", "sum": "求和", "count": "笔数", "share": "占比"}
        is_rate = bool(y and self._is_rate_metric(y))
        # 是否为 0/1 二值标记列（flag）。这种列 sum 即"=1 的样本数"，需要重新解读语义
        is_binary_flag = False
        if y is not None and df is not None:
            try:
                if y in df.columns:
                    ser = pd.to_numeric(df[y], errors="coerce").dropna()
                    if len(ser) > 0:
                        uniq = set(ser.unique().tolist())
                        if uniq and uniq.issubset({0, 1, 0.0, 1.0}):
                            is_binary_flag = True
            except Exception:
                is_binary_flag = False

        # 推断单位
        unit = ""
        if is_rate:
            unit = "0~1 比率（=均值，可乘100看百分比）"
        elif is_binary_flag and agg == "sum":
            unit = "样本数（=1 的笔数）"
        elif is_binary_flag and agg == "mean":
            unit = "0~1 占比/触发率"
        elif y:
            yl = str(y).lower()
            if any(k in y or k in yl for k in ["金额", "余额", "amount", "balance"]):
                unit = "金额合计"
            elif any(k in y or k in yl for k in ["笔数", "户数", "件数", "count", "qty"]):
                unit = "笔数/条数合计"

        # 若是 flag 列，把"求和"重命名为业务化口径
        if is_binary_flag and agg == "sum":
            agg_label_map = {**agg_label_map, "sum": "样本数（=1 的笔数）"}
        elif is_binary_flag and agg == "mean":
            agg_label_map = {**agg_label_map, "mean": "触发率（=1 的占比）"}

        # 时序图：补 time grain
        grain_label = ""
        if time_grain:
            grain_label = {"D": "日度", "W": "周度", "M": "月度", "Q": "季度"}.get(time_grain, "")

        # 拼 text
        agg_human = agg_label_map.get(agg or "", agg or "")
        parts: List[str] = []
        if chart_type in {"line", "multi_line", "area", "stacked_area"}:
            head = f"{grain_label}{agg_human}".strip() if grain_label else agg_human
            parts.append(f"y 轴：{head} · {y_label}" if head else f"y 轴：{y_label}")
            if g_label:
                parts.append(f"按 {g_label} 分组")
        elif chart_type in {"bar", "hbar", "ranking"}:
            parts.append(f"y 轴：各 {x_label} 的 {y_label} {agg_human}".strip())
        elif chart_type in {"grouped_bar", "stacked_bar", "heatmap"}:
            parts.append(f"y 轴：各 {x_label} × {g_label} 的 {y_label} {agg_human}".strip())
        elif chart_type in {"pie", "donut"}:
            parts.append(f"扇区：各 {x_label} 在 {y_label} 上的占比")
        elif chart_type == "scatter":
            parts.append(f"y 轴：{y_label}（每个点为一行样本）")
        elif chart_type == "box":
            parts.append(f"y 轴：{y_label} 的分布（按 {x_label} 拆箱线）")
        elif chart_type == "combo_bar_line":
            parts.append(f"柱：{y_label} 求和；线：{self._label_of(extra.get('line_y') if extra else None, dd)}")
        elif chart_type == "risk_gauge":
            parts.append(f"指针：{y_label} 当前值")
        elif chart_type == "waterfall":
            parts.append("瀑布：从基线到结果的逐级增减")
        else:
            parts.append(f"y 轴：{y_label}")
        if unit and chart_type in {"line", "multi_line", "area", "stacked_area", "bar", "hbar", "grouped_bar", "stacked_bar", "heatmap"}:
            # 如果 unit 已经被 agg 标签吸收，就不要在末尾再追加一次
            if all(unit not in p for p in parts):
                parts.append(unit)
        text = " · ".join(p for p in parts if p)
        return {
            "text": text,
            "agg": agg,
            "agg_label": agg_human,
            "time_grain": time_grain,
            "time_grain_label": grain_label,
            "metric": y,
            "metric_label": y_label,
            "group": group,
            "group_label": g_label,
            "x": x,
            "x_label": x_label,
            "unit": unit,
            "is_rate": is_rate,
        }

    @staticmethod
    def _apply_dict_to_text(text: str, dd: Dict[str, str]) -> str:
        """把 text 中出现的英文列名替换为「中文释义（列名）」格式。"""
        if not text or not dd:
            return text
        # 按列名长度降序，避免短列名先匹配破坏长列名
        for col, desc in sorted(dd.items(), key=lambda kv: -len(kv[0])):
            if not col or col not in text:
                continue
            wrapped = f"{desc}（{col}）"
            # 已经包装过的不要再包
            if wrapped in text:
                continue
            text = text.replace(col, wrapped, 1)
        return text

    # -------------- helpers --------------

    def _compact_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        cols_meta = []
        for c in df.columns[:40]:
            dt = str(df[c].dtype)
            uniq = int(df[c].nunique(dropna=True))
            cols_meta.append({"col": c, "dtype": dt, "nunique": uniq})
        return {
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "columns": cols_meta,
            "sample_rows": df.head(3).astype(str).to_dict(orient="records"),
        }

    def _aggregate_time(self, df: pd.DataFrame, time_col: str, value_col: str,
                        group: Optional[str] = None,
                        agg: str = "mean") -> pd.DataFrame:
        """把原始数据按时间桶聚合。

        - 不传 group：返回 [time_col, value_col]（单系列）
        - 传 group：返回 [time_col, value_col, group]（long-format，多系列对比）
        - agg：mean | sum，"率/占比"类指标用 mean，"金额/笔数"类用 sum
        """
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

        # —— long-format（多系列）——
        if group and group in sub.columns:
            keys = ["_bucket", group]
            grouped = sub.groupby(keys, dropna=False)[value_col]
            agg_s = grouped.mean() if agg == "mean" else grouped.sum()
            out = agg_s.reset_index()
            out.rename(columns={"_bucket": time_col}, inplace=True)
            out = out.dropna(subset=[group])
            return out.sort_values([time_col, group])

        # —— 单系列 ——
        grouped = sub.groupby("_bucket")[value_col]
        agg_s = grouped.mean() if agg == "mean" else grouped.sum()
        out = agg_s.reset_index()
        out.columns = [time_col, value_col]
        return out.sort_values(time_col)

    @staticmethod
    def _is_rate_metric(col: str) -> bool:
        """率/占比/利率类指标用 mean；金额/笔数/总量用 sum。"""
        name = str(col).lower()
        rate_kw = ("率", "占比", "比例", "利率", "rate", "ratio", "pct", "percent", "share")
        return any(k in name for k in rate_kw)

    def _multi_trend_insight(self, df: pd.DataFrame, time_col: str,
                             value_col: str, group: str) -> str:
        """多系列时序的业务洞察：谁涨最快 / 谁跌最多 / 首末倍数 / 末值排名头。

        df 必须是 _aggregate_time(group=...) 产出的 long-format。
        """
        try:
            if df is None or df.empty or group not in df.columns:
                return ""
            pivot = df.pivot_table(index=time_col, columns=group,
                                   values=value_col, aggfunc="sum").sort_index()
            if pivot.shape[0] < 2 or pivot.shape[1] < 2:
                return ""

            first = pivot.iloc[0]
            last = pivot.iloc[-1]
            # 计算每个系列的首末变化率（避免 0 除）
            base = first.replace(0, pd.NA).abs()
            delta_pct = ((last - first) / base * 100).dropna()
            delta_abs = (last - first)

            parts: List[str] = []
            # 首末区间
            t0 = str(pivot.index[0])
            t1 = str(pivot.index[-1])
            parts.append(f"区间 {t0}→{t1}")

            # 末值 Top1
            top_last = last.sort_values(ascending=False)
            if not top_last.empty:
                parts.append(
                    f"末值最高：「{top_last.index[0]}」={float(top_last.iloc[0]):,.1f}"
                )

            # 涨幅 Top1（按百分比）
            if not delta_pct.empty:
                up = delta_pct.sort_values(ascending=False).iloc[0]
                up_name = delta_pct.sort_values(ascending=False).index[0]
                if up > 0:
                    parts.append(f"涨幅最大：「{up_name}」+{up:.1f}%")
                # 跌幅 Top1
                down = delta_pct.sort_values(ascending=True).iloc[0]
                down_name = delta_pct.sort_values(ascending=True).index[0]
                if down < 0 and down_name != up_name:
                    parts.append(f"跌幅最大：「{down_name}」{down:.1f}%")

            # 首末差异倍数（最强 vs 最弱）
            try:
                if not last.empty and last.min() > 0:
                    spread = float(last.max()) / float(last.min())
                    if spread >= 1.5:
                        parts.append(
                            f"末值差异：「{last.idxmax()}」是「{last.idxmin()}」的 {spread:.1f}×"
                        )
            except Exception:
                pass

            return "；".join(parts)
        except Exception as e:
            logger.debug("multi_trend_insight failed: %s", e)
            return ""

    def _trend_insight(self, df: pd.DataFrame, value_col: str) -> str:
        if len(df) < 2:
            return ""
        first = float(df[value_col].iloc[0])
        last = float(df[value_col].iloc[-1])
        peak_idx = int(df[value_col].idxmax())
        peak_period = str(df.iloc[peak_idx, 0])
        peak_val = float(df[value_col].iloc[peak_idx])
        if first == 0:
            return f"区间峰值出现在 {peak_period}（{peak_val:,.1f}）"
        delta = (last - first) / abs(first) * 100
        word = "上升" if delta > 0 else "下降"
        return f"首末值{word} {abs(delta):.1f}%；峰值出现在 {peak_period}（{peak_val:,.1f}）"

    def _bar_insight(self, df: pd.DataFrame, cat: str, value: str) -> str:
        s = df.groupby(cat)[value].sum().sort_values(ascending=False)
        if s.empty:
            return ""
        total = float(s.sum()) or 1.0
        top = s.iloc[0]
        top_share = top / total * 100
        head = min(3, len(s))
        head_share = s.iloc[:head].sum() / total * 100
        return f"头部「{s.index[0]}」占 {top_share:.1f}%；前 {head} 名合计 {head_share:.1f}%（CR{head}）"

    def _cross_insight(self, df: pd.DataFrame, cat: str, group: str, value: str) -> str:
        try:
            pivot = df.groupby([cat, group])[value].sum()
        except Exception:
            return ""
        if pivot.empty:
            return ""
        total = float(pivot.sum()) or 1.0
        top = pivot.sort_values(ascending=False).head(1)
        a, b = top.index[0]
        share = float(top.iloc[0]) / total * 100
        return f"最强组合：{a} × {b}，占 {share:.1f}%（建议作为重点观察单元）"

    def _pie_insight(self, df: pd.DataFrame, cat: str, value: str) -> str:
        s = df.groupby(cat)[value].sum().sort_values(ascending=False)
        if s.empty:
            return ""
        total = float(s.sum()) or 1.0
        top_share = s.iloc[0] / total * 100
        if top_share >= 50:
            return f"结构高度集中：{s.index[0]} 单一占比 {top_share:.1f}%，关注集中度风险"
        if top_share >= 30:
            return f"结构相对集中：{s.index[0]} 占 {top_share:.1f}%，可考虑多元化"
        return f"结构分散：第一名 {s.index[0]} 仅 {top_share:.1f}%，整体均衡"

    def _scatter_insight(self, df: pd.DataFrame, x: str, y: str) -> str:
        try:
            sub = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(sub) < 5:
                return ""
            corr = float(sub[x].corr(sub[y]))
            mood = "强正相关" if corr > 0.6 else "弱正相关" if corr > 0.2 else "弱负相关" if corr < -0.2 else "无显著相关"
            if corr <= -0.6:
                mood = "强负相关"
            return f"皮尔森相关 r={corr:.2f}（{mood}）"
        except Exception:
            return ""

    def _radar_metrics(self, df: pd.DataFrame, x: str, y: str) -> Dict[str, float]:
        try:
            s = df.groupby(x)[y].mean().sort_values(ascending=False).head(8)
            return {str(k): float(v) for k, v in s.items()}
        except Exception:
            return {}

    def _pick_time(self, df: pd.DataFrame) -> Optional[str]:
        for c in df.columns:
            n = str(c).lower()
            if any(h in n for h in _TIME_HINTS):
                return c
        for c in df.columns:
            if "datetime" in str(df[c].dtype):
                return c
        return None

    def _numeric_cols(self, df: pd.DataFrame) -> List[str]:
        cols = df.select_dtypes(include=["number"]).columns.tolist()
        out = []
        id_kw = ("id", "编号", "num", "序号", "cus_num", "uid")
        n = len(df)
        for c in cols:
            cl = str(c).lower()
            if any(k in cl for k in id_kw):
                continue
            if n > 0 and df[c].nunique(dropna=True) > 0.95 * n:
                continue
            out.append(c)
        return out

    def _cat_cols(self, df: pd.DataFrame) -> List[str]:
        out = []
        for c in df.columns:
            if df[c].dtype != "object":
                continue
            uniq = df[c].astype(str).nunique(dropna=True)
            if 2 <= uniq <= 50:
                out.append(c)
        return out

    def _pick_dim(self, cat_cols: List[str]) -> Optional[str]:
        for kw in _DIM_PRIORITY:
            for c in cat_cols:
                if kw in str(c):
                    return c
        return cat_cols[0] if cat_cols else None

    def _pick_value(self, df: pd.DataFrame, numeric_cols: List[str]) -> Optional[str]:
        for kw in _VALUE_HINTS:
            for c in numeric_cols:
                if kw in str(c).lower() or kw in str(c):
                    return c
        if numeric_cols:
            variances = df[numeric_cols].var(numeric_only=True).sort_values(ascending=False)
            if len(variances) > 0:
                return str(variances.index[0])
        return None

    # -------------- 信贷专项注入 --------------

    def _risk_special_plans(self, df: pd.DataFrame, field_roles: Dict[str, List[str]],
                            ctx: AnalysisContext) -> List[Dict[str, Any]]:
        """根据字段角色 + analytics_results 自动追加 risk_gauge / ranking / waterfall。

        - 有 target_flag/target_rate + entity → ranking（机构风险排名）
        - 有 target_flag/target_rate            → risk_gauge（整体风险水平）
        - 有 attribution 算子结果              → waterfall（归因瀑布）
        - 有 frequency + target                → combo_bar_line（频次×风险率）
        """
        out: List[Dict[str, Any]] = []
        target = (field_roles.get("target_rate") or field_roles.get("target_flag") or [None])[0]
        entity = (field_roles.get("entity") or [None])[0]
        freq = (field_roles.get("frequency") or [None])[0]
        analytics = ctx.analytics_results or []

        if target and entity and entity in df.columns and target in df.columns:
            out.append({"chart_type": "ranking", "x": entity, "y": target, "top_n": 10,
                         "title": f"{entity} 风险排名", "description": f"按 {target} 高低对 {entity} Top10 排序"})

        if target and target in df.columns:
            try:
                series = pd.to_numeric(df[target], errors="coerce").dropna()
                if not series.empty:
                    val = float(series.mean())
                    if np.isfinite(val):
                        out.append({"chart_type": "risk_gauge", "x": target, "y": target,
                                     "value": val,
                                     "title": f"{target} 风险水平", "subtitle": "全样本均值",
                                     "description": f"{target} 当前整体值 vs 风险阈值（绿/黄/橙/红）"})
            except Exception:
                pass

        # 从算子的 attribution 结果取 waterfall items
        for r in analytics:
            if r.get("strategy") == "attribution" and r.get("ok"):
                items = (r.get("chart_hint") or {}).get("items")
                if items:
                    out.append({"chart_type": "waterfall", "x": "factor", "y": "value",
                                 "items": items,
                                 "title": "Rate × Volume 归因瀑布",
                                 "description": "把目标变化拆为基线/Rate效应/各主体贡献"})
                break

        if freq and target and freq in df.columns and target in df.columns:
            out.append({"chart_type": "combo_bar_line", "x": freq, "y": "_count",
                         "group": target,
                         "title": f"{freq}×{target} 量价图",
                         "description": f"按 {freq} 看样本量（柱）与 {target}（线）"})
            # combo 需要 _count 列：在 df 中加一个常量
            if "_count" not in df.columns:
                df["_count"] = 1

        return out

    @staticmethod
    def _waterfall_items_from_df(df: pd.DataFrame, label_col: str, value_col: str) -> List[Dict[str, Any]]:
        """从 df 构造 waterfall items：按 label 求和。"""
        try:
            s = df.groupby(label_col)[value_col].sum().sort_values(ascending=False).head(8)
            return [{"label": str(k), "value": float(v)} for k, v in s.items()]
        except Exception:
            return []

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {"charts": len(ctx.charts)}
