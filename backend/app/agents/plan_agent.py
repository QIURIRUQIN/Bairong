"""PlanAgent —— 在正式分析（findings/charts）开始前，先生成一份「分析计划」。

为什么需要这个 agent？
- 直接把 data_summary 喂给 ChartAgent / AnalysisAgent，LLM 会"放飞"分析所有数值列，
  包括 cus_num 这种本应是 ID 的字段，产生无意义图表；
- 没有把"用户对话里说过的子任务"显式拆解 → 下游分不清哪些图为哪个子任务服务。

PlanAgent 做的事：
1. 让 LLM 基于「用户对话历史 + data_summary + data_dictionary + field_roles」一次性产出：
   - 字段分类（metrics / dimensions / time / id_blacklist / other_irrelevant）
   - 子意图拆解（每条 sub_intent 有 id、question、建议的图表草案、purpose）
   - 一段 markdown 计划，供前端展示
2. 输出写到 ctx.analysis_plan，下游 ChartAgent / AnalysisAgent 都用它作硬约束。

约束实现：ChartAgent._render_plan 会 reject 任何 x/y/group 命中 id_blacklist / other_irrelevant
的图；并要求每张图带 answers_sub_intent + purpose。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from ..core.llm import llm
from ..core.schemas import AnalysisContext
from .base import BaseAgent
from .chart_request import collect_requirement_blob, resolve_requested_chart_count
from .prompt_utils import format_conversation_block


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """你是信贷分析的「分析计划制定」专家。

任务：基于「用户在多轮对话中提出的诉求 + 数据集字段说明」，制定一份严谨的分析计划。

核心原则：
1) **理解字段含义优先**：必须先判断每个字段是否值得分析。ID 类（如客户号、订单号、cus_num、loan_id、
   user_id 等几乎全唯一的字段）以及无业务含义的技术字段（如某些索引列、时间戳的毫秒部分），
   必须放入 `id_blacklist` 或 `other_irrelevant`，**严禁出现在 metrics/dimensions 里**。
2) **每个子意图必须能用现有字段回答**：如果用户问的字段在数据里找不到，请在 sub_intents 里
   明确说"无法直接回答（缺字段 X），改用最接近的代理指标 Y"。
3) **图表草案要明确"为什么出这张图"**：每个 expected_charts 项必须有 purpose 字段，
   说明这张图能回答用户的什么具体问题。
4) **不要堆砌**：宁可少出几条 sub_intent，也不要为了凑数把不相关的指标硬塞进去。
"""


class PlanAgent(BaseAgent):
    name = "plan"
    description = "制定分析计划（字段筛选 + 子意图拆解 + 图表草案）"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        is_basic = (getattr(ctx, "analysis_mode", "deep") or "deep").lower() == "basic"

        # 没有数据 / LLM 不可用：用一个最小启发式占位
        if not llm.available or not ctx.data_summary or not ctx.data_summary.get("available"):
            plan = self._fallback_plan(ctx)
            if is_basic:
                plan = self._apply_basic_chart_limit(plan, ctx)
            ctx.analysis_plan = plan
            return ctx

        try:
            plan = await self._llm_plan(ctx)
            # 合并启发式得到的 id_blacklist（field_roles.id 必进黑名单）
            plan = self._enforce_id_blacklist(plan, ctx)
            if is_basic:
                plan = self._apply_basic_chart_limit(plan, ctx)
            # 生成 plan_markdown
            plan["plan_markdown"] = self._render_markdown(plan)
            ctx.analysis_plan = plan
        except Exception as e:
            logger.warning("plan agent failed, fallback. err=%s", e)
            plan = self._fallback_plan(ctx)
            if is_basic:
                plan = self._apply_basic_chart_limit(plan, ctx)
            ctx.analysis_plan = plan
        return ctx

    # ---------------- LLM 主路径 ----------------
    async def _llm_plan(self, ctx: AnalysisContext) -> Dict[str, Any]:
        ds = ctx.data_summary or {}
        cols = ds.get("columns") or []
        cols_meta: List[Dict[str, Any]] = []
        for c in cols[:60]:
            if isinstance(c, dict):
                cols_meta.append({
                    "name": c.get("name"),
                    "dtype": c.get("dtype"),
                    "nunique": c.get("nunique"),
                    "missing": c.get("missing"),
                    "sample": (c.get("examples") or c.get("samples") or [])[:5],
                })
            else:
                cols_meta.append({"name": str(c)})
        field_roles = ds.get("field_roles") or {}

        # 数据字典块
        dict_lines = []
        for k, v in (ctx.data_dictionary or {}).items():
            dict_lines.append(f"- {k}: {v}")
        dict_block = "\n".join(dict_lines) if dict_lines else "（未上传数据字典）"

        convo = format_conversation_block(
            ctx.conversation_history,
            title="用户对话历史（必须把其中显式提出的每个子任务都拆进 sub_intents）",
        )

        is_basic = (getattr(ctx, "analysis_mode", "deep") or "deep").lower() == "basic"
        req_n = getattr(ctx, "requested_chart_count", None)
        if req_n is None and is_basic:
            req_n = resolve_requested_chart_count(
                ctx.extra_instructions, ctx.conversation_history, ctx.topic,
            )
        req_blob = collect_requirement_blob(
            ctx.extra_instructions, ctx.conversation_history, ctx.topic,
        ) if is_basic else ""
        mode_block = ""
        if is_basic:
            cap_line = (
                f"  · **硬性上限：本次只允许 {req_n} 张图**（用户已明确数量或编号条数）。\n"
                if req_n
                else "  · 若用户用（1）（2）编号或「画 N 张图」说明了数量，必须严格遵守，不得超出。\n"
            )
            mode_block = (
                "[当前模式] basic（基础分析）\n"
                "  · 严格按用户原话拆解：用户要几张图就只生成几条 sub_intent，每条 **仅 1 张** expected_charts。\n"
                "  · 严禁补充用户没要求的趋势/分布/相关性等「顺手分析」。\n"
                + cap_line
                + (f"\n[用户完整需求原文]\n{req_blob[:2000]}\n\n" if req_blob else "\n")
            )
        else:
            mode_block = "[当前模式] deep（深度分析）\n  · 可在用户诉求基础上补充必要的归因/对比/趋势视角。\n\n"

        prompt = f"""[主题] {ctx.topic}
[受众] {ctx.audience or "管理层"}
{mode_block}{convo if convo else ""}

[数据集字段元信息]
rows={ds.get("rows")} cols={ds.get("cols")}
{json.dumps(cols_meta, ensure_ascii=False)[:5500]}

[字段角色（系统启发式推断，role=id 的字段一定要进 id_blacklist）]
{json.dumps(field_roles, ensure_ascii=False)[:1500]}

[数据字典（列名 → 业务释义；判断字段含义时以此为权威）]
{dict_block}

请输出严格 JSON：
{{
  "intent_summary": "一句话总结用户希望解决的问题（≤80 字）",
  "field_classification": {{
    "metrics":     ["业务指标列名", ...],     // 真正能反映业务结果的数值/标记列
    "dimensions":  ["维度列名", ...],         // 类别维度，可用于分组对比
    "time":        ["时间列名", ...],
    "id_blacklist":["客户号/订单号等 ID 列", ...],
    "other_irrelevant":["其他不值得分析的列", ...]
  }},
  "sub_intents": [
    {{
      "id": "S1",
      "question": "对应用户原话的一条具体诉求（≤40 字）",
      "expected_charts": [
        {{
          "chart_type": "pie|donut|bar|hbar|multi_line|stacked_area|stacked_bar|grouped_bar|heatmap|ranking|combo_bar_line|risk_gauge|line|area",
          "x": "列名（必须在 metrics/dimensions/time 中，禁止使用 id_blacklist）",
          "y": "列名（必须在 metrics 中）",
          "group": "可选分组列（必须在 dimensions 中）",
          "purpose": "这张图能回答 sub_intent 的什么具体问题（≤40 字）"
        }}
      ]
    }}
  ]
}}

硬性要求：
1) `id_blacklist` 必须包含所有 role=id 的字段，外加任何唯一值占比 > 90% 的列；
2) 用户对话里显式提到的每个子任务都必须有一条 sub_intent 对应；
3) `expected_charts` 中 x/y/group 任何一个落在 id_blacklist 或 other_irrelevant 里都视为不合格；
4) `purpose` 字段必填且要具体，不能写"分析数据"这种空话；
5) 若数据缺关键字段，请在对应 sub_intent.question 末尾标注"⚠️ 数据缺 X，将用 Y 近似"。
"""
        obj = llm.chat_json(prompt, system=SYSTEM_PROMPT)
        if not isinstance(obj, dict):
            raise ValueError("plan json not dict")
        # 兜底字段
        obj.setdefault("intent_summary", "")
        obj.setdefault("field_classification", {})
        obj.setdefault("sub_intents", [])
        return obj

    # ---------------- 兜底 / 强约束 ----------------
    def _enforce_id_blacklist(self, plan: Dict[str, Any], ctx: AnalysisContext) -> Dict[str, Any]:
        """无论 LLM 怎么说，把 field_roles.id 全部强制塞进 id_blacklist。
        并且从 metrics/dimensions 里删掉这些 ID 列。
        """
        ds = ctx.data_summary or {}
        roles = (ds.get("field_roles") or {})
        forced_ids = list(roles.get("id") or [])

        fc = plan.get("field_classification") or {}
        # 列表化
        for k in ("metrics", "dimensions", "time", "id_blacklist", "other_irrelevant"):
            v = fc.get(k)
            if not isinstance(v, list):
                fc[k] = []
        # 强制并入
        for c in forced_ids:
            if c not in fc["id_blacklist"]:
                fc["id_blacklist"].append(c)
        # 从 metrics / dimensions 删除 ID 列
        fc["metrics"] = [c for c in fc["metrics"] if c not in fc["id_blacklist"]]
        fc["dimensions"] = [c for c in fc["dimensions"] if c not in fc["id_blacklist"]]
        plan["field_classification"] = fc

        # 同时在 sub_intents 里清掉用了 ID 的草图
        cleaned = []
        for si in plan.get("sub_intents") or []:
            charts = []
            for ch in si.get("expected_charts") or []:
                cols_used = [ch.get("x"), ch.get("y"), ch.get("group")]
                if any(c and c in fc["id_blacklist"] for c in cols_used):
                    continue
                charts.append(ch)
            si["expected_charts"] = charts
            cleaned.append(si)
        plan["sub_intents"] = cleaned
        return plan

    def _apply_basic_chart_limit(self, plan: Dict[str, Any], ctx: AnalysisContext) -> Dict[str, Any]:
        """基础模式：把 sub_intents / expected_charts 裁剪到用户要求的张数。"""
        limit = getattr(ctx, "requested_chart_count", None)
        if limit is None:
            limit = resolve_requested_chart_count(
                ctx.extra_instructions, ctx.conversation_history, ctx.topic,
            )
        if not limit or limit < 1:
            # 无明确数量时：每个 sub_intent 最多 1 张图，总 sub_intent 不超过 3
            trimmed: List[Dict[str, Any]] = []
            for si in (plan.get("sub_intents") or [])[:3]:
                si = dict(si)
                charts = (si.get("expected_charts") or [])[:1]
                si["expected_charts"] = charts
                if charts:
                    trimmed.append(si)
            plan["sub_intents"] = trimmed
            return plan

        flat: List[Dict[str, Any]] = []
        meta: List[Dict[str, Any]] = []
        for si in plan.get("sub_intents") or []:
            sid = si.get("id")
            question = si.get("question") or ""
            for ch in si.get("expected_charts") or []:
                if isinstance(ch, dict):
                    flat.append(dict(ch))
                    meta.append({"id": sid, "question": question})
        if len(flat) > limit:
            flat = flat[:limit]
            meta = meta[:limit]

        new_sis: List[Dict[str, Any]] = []
        for i, ch in enumerate(flat):
            m = meta[i] if i < len(meta) else {}
            new_sis.append({
                "id": m.get("id") or f"S{i + 1}",
                "question": m.get("question") or ch.get("purpose") or f"图表 {i + 1}",
                "expected_charts": [ch],
            })
        plan["sub_intents"] = new_sis
        plan["intent_summary"] = (plan.get("intent_summary") or "") + f"（按需出图：共 {limit} 张）"
        return plan

    def _fallback_plan(self, ctx: AnalysisContext) -> Dict[str, Any]:
        ds = ctx.data_summary or {}
        roles = ds.get("field_roles") or {}
        id_cols = list(roles.get("id") or [])
        metrics = list(roles.get("target_flag") or []) + list(roles.get("target_rate") or [])
        metrics += list(roles.get("amount") or []) + list(roles.get("frequency") or [])
        dims = list(roles.get("entity") or []) + list(roles.get("segment") or [])
        times = list(roles.get("time") or [])
        # 去重 + 去除 id
        def _dedup(xs):
            out = []
            for x in xs:
                if x and x not in id_cols and x not in out:
                    out.append(x)
            return out
        plan = {
            "intent_summary": ctx.topic or "未提供分析主题",
            "field_classification": {
                "metrics": _dedup(metrics),
                "dimensions": _dedup(dims),
                "time": _dedup(times),
                "id_blacklist": id_cols,
                "other_irrelevant": [],
            },
            "sub_intents": [],
        }
        plan["plan_markdown"] = self._render_markdown(plan)
        return plan

    @staticmethod
    def _render_markdown(plan: Dict[str, Any]) -> str:
        fc = plan.get("field_classification") or {}
        lines: List[str] = []
        lines.append("📋 **分析计划**")
        lines.append("")
        if plan.get("intent_summary"):
            lines.append(f"**总体意图**：{plan['intent_summary']}")
            lines.append("")
        lines.append("**字段分类**")
        if fc.get("metrics"):
            lines.append(f"- 业务指标（metrics）：{ '、'.join(fc['metrics']) }")
        if fc.get("dimensions"):
            lines.append(f"- 分组维度（dimensions）：{ '、'.join(fc['dimensions']) }")
        if fc.get("time"):
            lines.append(f"- 时间字段（time）：{ '、'.join(fc['time']) }")
        if fc.get("id_blacklist"):
            lines.append(f"- ⛔ 不参与分析的 ID 字段：{ '、'.join(fc['id_blacklist']) }")
        if fc.get("other_irrelevant"):
            lines.append(f"- ⛔ 其他不分析的字段：{ '、'.join(fc['other_irrelevant']) }")
        lines.append("")
        sis = plan.get("sub_intents") or []
        if sis:
            lines.append(f"**用户诉求拆解（共 {len(sis)} 条）**")
            for si in sis:
                lines.append("")
                lines.append(f"- **{si.get('id','?')}** · {si.get('question','')}")
                for ch in si.get("expected_charts") or []:
                    bits = []
                    if ch.get("chart_type"):
                        bits.append(ch["chart_type"])
                    if ch.get("x"):
                        bits.append(f"x={ch['x']}")
                    if ch.get("y"):
                        bits.append(f"y={ch['y']}")
                    if ch.get("group"):
                        bits.append(f"group={ch['group']}")
                    head = " · ".join(bits)
                    purpose = ch.get("purpose") or ""
                    lines.append(f"    - {head}｜{purpose}")
        return "\n".join(lines)

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        plan = ctx.analysis_plan or {}
        return {
            "intent_summary": plan.get("intent_summary"),
            "sub_intents": len(plan.get("sub_intents") or []),
            "id_blacklist": (plan.get("field_classification") or {}).get("id_blacklist") or [],
        }
