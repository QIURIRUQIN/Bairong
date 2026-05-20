"""ChartIntentAgent —— 基础分析专用的「图表意图识别」智能体。

在 ChartAgent 绘图之前，把用户在对话里的要求解析为**固定数量、字段明确**的图表规格，
避免 PlanAgent/ChartAgent 的通用 LLM 规划产出 10+ 张覆盖性图表。

输出写入 ctx.chart_intents（list）与 ctx.chart_intent_markdown（前端展示）。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from ..core.llm import llm
from ..core.schemas import AnalysisContext
from . import chart_builder as cb
from .base import BaseAgent
from .chart_request import (
    collect_requirement_blob,
    enforce_basic_chart_count,
    split_numbered_requirements,
)
from .prompt_utils import format_conversation_block


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """你是「基础分析」模式下的图表意图识别专家。

任务：阅读用户对话与数据字段，把用户**明确要求绘制的每一张图**解析为一条 chart_intent。
你必须做到：
1) **数量严格一致**：用户要 N 张图（或列出 N 条编号需求），就只输出 N 条 chart_intent，禁止额外补充。
2) **类型与含义明确**：为每张图选定最合适的 chart_type，并写清 purpose（业务问题）与 data_spec（取数口径）。
3) **字段必须来自数据列清单**：x/y/group 只能是已存在的列名；禁止编造列。
4) **ID 列禁止作图**：cus_num、客户号等唯一键不能作为 x/y/group。

chart_type 只能从以下枚举中选择：
line, multi_line, area, stacked_area, bar, hbar, grouped_bar, stacked_bar,
pie, donut, scatter, box, heatmap, radar, ranking, combo_bar_line, waterfall, risk_gauge

选图建议：
- 按机构/渠道等维度看占比 → pie 或 donut（x=维度列，y=0/1 标记列或计数）
- 全样本单一占比 → donut（x 可用常量维度或单一维度，y=标记列）
- 按时间+机构看数量/趋势 → multi_line（x=时间列，y=指标，group=机构维度）
- Top 排名 → ranking 或 bar

data_spec 需说明：聚合方式（sum/mean/count/rate）、时间粒度（M/W/D 如有）、y 轴业务含义。
"""


# 常见 LLM 别名 → chart_builder.RENDERERS 键
_CHART_TYPE_ALIASES = {
    "stacked bar": "stacked_bar",
    "stacked_bar_chart": "stacked_bar",
    "stacked bar chart": "stacked_bar",
    "grouped bar": "grouped_bar",
    "bar chart": "bar",
    "line chart": "line",
    "pie chart": "pie",
    "donut chart": "donut",
    "multi line": "multi_line",
    "multiline": "multi_line",
    "stacked area": "stacked_area",
    "heatmap chart": "heatmap",
}


class ChartIntentAgent(BaseAgent):
    name = "chart_intent"
    description = "基础分析：识别用户要画几张图、每张图的类型/字段/业务含义"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        if (ctx.analysis_mode or "deep").lower() != "basic":
            return ctx

        limit = enforce_basic_chart_count(
            ctx.extra_instructions,
            ctx.conversation_history,
            ctx.topic,
            pending={"requested_chart_count": getattr(ctx, "requested_chart_count", None)},
        )
        ctx.requested_chart_count = limit

        ds = ctx.data_summary or {}
        columns = self._column_names(ds)
        field_roles = ds.get("field_roles") or {}
        id_blacklist = set(field_roles.get("id") or [])

        intents: List[Dict[str, Any]] = []
        if llm.available and columns:
            try:
                intents = await self._llm_intents(ctx, limit, columns, field_roles, id_blacklist)
            except Exception as e:
                logger.warning("chart_intent LLM failed: %s", e)

        if len(intents) < limit:
            rule_extra = self._rule_intents(
                ctx, limit, columns, field_roles, id_blacklist,
                existing=intents,
            )
            seen = {self._intent_key(i) for i in intents}
            for it in rule_extra:
                k = self._intent_key(it)
                if k not in seen:
                    intents.append(it)
                    seen.add(k)
                if len(intents) >= limit:
                    break

        intents = intents[:limit]
        # 规范化并校验
        intents = [self._normalize_intent(it, columns, id_blacklist) for it in intents]
        intents = [it for it in intents if it.get("chart_type") and it.get("x") and it.get("y")][:limit]

        ctx.chart_intents = intents
        ctx.chart_intent_markdown = self._render_markdown(intents, limit)
        plan = dict(ctx.analysis_plan or {})
        plan["chart_intents"] = intents
        plan["chart_intent_markdown"] = ctx.chart_intent_markdown
        plan["requested_chart_count"] = limit
        ctx.analysis_plan = plan
        return ctx

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {
            "requested_chart_count": ctx.requested_chart_count,
            "chart_intents_count": len(ctx.chart_intents or []),
        }

    @staticmethod
    def _column_names(ds: Dict[str, Any]) -> List[str]:
        cols = ds.get("columns") or []
        out: List[str] = []
        for c in cols:
            if isinstance(c, dict):
                n = c.get("name")
            else:
                n = str(c)
            if n:
                out.append(str(n))
        return out

    @staticmethod
    def _intent_key(it: Dict[str, Any]) -> Tuple:
        return (
            it.get("chart_type"),
            it.get("x"),
            it.get("y"),
            it.get("group"),
        )

    async def _llm_intents(
        self,
        ctx: AnalysisContext,
        limit: int,
        columns: List[str],
        field_roles: Dict[str, List[str]],
        id_blacklist: set,
    ) -> List[Dict[str, Any]]:
        req_blob = collect_requirement_blob(
            ctx.extra_instructions, ctx.conversation_history, ctx.topic,
        )
        convo = format_conversation_block(
            ctx.conversation_history,
            title="用户对话（必须逐条映射到 chart_intent，不得遗漏或新增）",
        )
        dict_lines = [f"- {k}: {v}" for k, v in (ctx.data_dictionary or {}).items() if k in columns][:50]
        plan_fc = (ctx.analysis_plan or {}).get("field_classification") or {}

        prompt = f"""[硬性约束] 必须输出恰好 {limit} 条 chart_intent（用户要求 {limit} 张图）。

{convo}

[用户需求全文]
{req_blob[:3500]}

[可用列名]
{json.dumps(columns[:80], ensure_ascii=False)}

[字段角色]
{json.dumps(field_roles, ensure_ascii=False)[:1200]}

[PlanAgent 字段分类（优先使用）]
{json.dumps(plan_fc, ensure_ascii=False)[:1500]}

[数据字典]
{chr(10).join(dict_lines) if dict_lines else "（无）"}

输出严格 JSON：
{{
  "chart_intents": [
    {{
      "id": "C1",
      "user_request": "用户原话对应片段（≤60字）",
      "title": "图表标题（≤16字）",
      "chart_type": "pie|donut|bar|multi_line|...",
      "x": "列名",
      "y": "列名",
      "group": "可选分组列或 null",
      "top_n": 10,
      "purpose": "这张图回答什么业务问题（≤50字）",
      "data_spec": {{
        "aggregate": "sum|mean|count|rate",
        "time_grain": "M|W|D|null",
        "y_meaning": "y 轴业务含义（如：风险标记=1 的笔数）",
        "metrics": ["用到的指标列"],
        "dimensions": ["用到的维度列"]
      }}
    }}
  ]
}}
"""
        obj = llm.chat_json(prompt, system=SYSTEM_PROMPT, temperature=0.1)
        raw = obj.get("chart_intents") or []
        return [x for x in raw if isinstance(x, dict)][:limit]

    def _rule_intents(
        self,
        ctx: AnalysisContext,
        limit: int,
        columns: List[str],
        field_roles: Dict[str, List[str]],
        id_blacklist: set,
        existing: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        blob = collect_requirement_blob(
            ctx.extra_instructions, ctx.conversation_history, ctx.topic,
        )
        segments = split_numbered_requirements(blob)
        if not segments:
            segments = [blob[:200]] if blob else []

        metric_pool = (
            (field_roles.get("target_flag") or [])
            + (field_roles.get("target_rate") or [])
            + (field_roles.get("amount") or [])
        )
        metrics = [c for c in metric_pool if c in columns and c not in id_blacklist]
        dim_pool = (field_roles.get("entity") or []) + (field_roles.get("segment") or [])
        dims = [c for c in dim_pool if c in columns and c not in id_blacklist]
        times = [c for c in (field_roles.get("time") or []) if c in columns]

        # 从文本猜列名
        def _pick_col(hints: List[str], pool: List[str]) -> Optional[str]:
            bl = blob.lower()
            for c in pool:
                if c.lower() in bl:
                    return c
            for h in hints:
                for c in columns:
                    if h in c.lower() and c not in id_blacklist:
                        return c
            return pool[0] if pool else None

        y_col = _pick_col(["fraud", "flag", "risk", "风险"], metrics) or _pick_col([], [
            c for c in columns if c not in id_blacklist
            and any(k in c.lower() for k in ("flag", "risk", "fraud"))
        ])
        dim_col = _pick_col(["org", "机构", "apply_org", "type", "渠道"], dims)
        time_col = _pick_col(["date", "time", "user_date", "日期"], times)

        out: List[Dict[str, Any]] = []
        for i, seg in enumerate(segments[:limit]):
            seg_l = seg.lower()
            cid = f"C{i + 1}"
            ct = x = g = purpose = None
            y_use = y_col
            if any(k in seg for k in ("占比", "比例", "构成", "份额")):
                if any(k in seg for k in ("各机构", "按机构", "apply_org", "机构")) and dim_col and y_col:
                    ct, x, g = "donut", dim_col, None
                    if "堆叠" in seg or "stacked" in seg_l:
                        ct = "stacked_bar"
                    purpose = f"各{dim_col}的{y_col}占比"
                elif y_col:
                    ct, x, g = "donut", dim_col or columns[0] if columns else y_col, None
                    purpose = f"全样本 {y_col} 占比"
            elif any(k in seg for k in ("趋势", "变化", "按月", "每月", "时间", "月度")):
                if not time_col or not y_col:
                    continue
                ct = "multi_line" if dim_col else "line"
                x, g = time_col, dim_col if ct == "multi_line" else None
                purpose = f"按时间看{y_col}变化"
            elif dim_col and y_col:
                ct, x, g, purpose = "bar", dim_col, None, seg[:40]
            if not ct or not x or not y_use:
                continue
            out.append({
                "id": cid,
                "user_request": seg[:80],
                "title": (purpose or seg)[:16],
                "chart_type": ct,
                "x": x,
                "y": y_use,
                "group": g,
                "top_n": 10,
                "purpose": purpose or seg[:50],
                "data_spec": {
                    "aggregate": "sum",
                    "time_grain": "M" if time_col and ct in ("multi_line", "line") else None,
                    "y_meaning": f"{y_use} 聚合",
                    "metrics": [y_use],
                    "dimensions": [d for d in [dim_col, time_col] if d],
                },
            })
        return out

    def _normalize_intent(
        self, it: Dict[str, Any], columns: List[str], id_blacklist: set,
    ) -> Dict[str, Any]:
        it = dict(it)
        ct = str(it.get("chart_type") or "").strip().lower()
        ct = _CHART_TYPE_ALIASES.get(ct, ct)
        if ct not in cb.RENDERERS:
            # 模糊匹配
            for k in cb.RENDERERS:
                if k in ct or ct in k:
                    ct = k
                    break
        it["chart_type"] = ct if ct in cb.RENDERERS else ""

        for key in ("x", "y", "group"):
            v = it.get(key)
            if v and (v not in columns or v in id_blacklist):
                it[key] = None
        if it.get("group") and it["group"] not in columns:
            it["group"] = None
        return it

    @staticmethod
    def _render_markdown(intents: List[Dict[str, Any]], limit: int) -> str:
        lines = [
            "🎯 **图表意图识别**（基础分析专用）",
            "",
            f"用户要求 **{limit}** 张图，已识别 **{len(intents)}** 条可执行意图：",
            "",
        ]
        for it in intents:
            ds = it.get("data_spec") or {}
            agg = ds.get("aggregate") or "—"
            ym = ds.get("y_meaning") or ds.get("y_meaning", "—")
            lines.append(f"### {it.get('id', '?')} · {it.get('title', '')}")
            lines.append(f"- **用户原话**：{it.get('user_request', '')}")
            lines.append(f"- **图类型**：`{it.get('chart_type')}`")
            lines.append(
                f"- **取数**：x=`{it.get('x')}` · y=`{it.get('y')}`"
                + (f" · group=`{it.get('group')}`" if it.get("group") else "")
            )
            lines.append(f"- **聚合/口径**：{agg} · {ym}")
            lines.append(f"- **目的**：{it.get('purpose', '')}")
            lines.append("")
        return "\n".join(lines)


chart_intent_agent = ChartIntentAgent()
