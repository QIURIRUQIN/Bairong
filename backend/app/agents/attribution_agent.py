import json
from typing import Any, Dict

from ..core.llm import llm
from ..core.schemas import AnalysisContext, AttributionItem
from .base import BaseAgent


SYSTEM_PROMPT = """你是信贷归因分析专家。
请把每个关键发现拆分到「内部因素 / 外部因素（含监管）」，并给出清晰的影响路径与时滞判断。

写作要求：
1) `impact_path` 必须是「原因 → 传导环节 → 结果」式因果链，**不少于 30 字**，禁止只写"传导到结果"这种空话；
2) `mechanism`：80-200 字详细机制描述，解释为什么这个因素会产生该结果，可以包含业务直觉、行业经验；
3) 内部因素聚焦：定价/审批/额度策略、风控模型阈值、催收效率、产品结构、客群准入、渠道质量等；
4) 外部因素聚焦：宏观经济、行业景气、利率环境、监管政策、季节性、竞争对手动作；
5) 严禁编造政策事实；外部归因须基于已提供的 RAG 材料 / 政策研究产物，材料未覆盖时把 evidence 留空并降级。
"""


class AttributionAgent(BaseAgent):
    name = "attribution"
    description = "把分析发现映射到内部/外部因素，输出归因链路。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        if not llm.available or not ctx.findings:
            ctx.attributions = self._fallback(ctx)
            return ctx

        findings_block = "\n".join(f"- {f.id}: {f.finding}" for f in ctx.findings)
        rag_block = "\n".join(
            f"- [{c.get('category')}] {c.get('title')}: {c.get('text','')[:240]}"
            for c in (ctx.rag_chunks or [])[:6]
        ) or "（无）"
        from .prompt_utils import format_conversation_block
        convo_block = format_conversation_block(
            ctx.conversation_history,
            title="用户对话历史（推断业务背景与隐性诉求，辅助归因方向）",
        )
        if convo_block:
            convo_block = convo_block + "\n"

        prompt = f"""
[主题] {ctx.topic}
{convo_block}[关键发现]
{findings_block}

[RAG材料]
{rag_block}

请输出严格 JSON：
{{
  "attributions": [
    {{
      "phenomenon": "对应的发现描述（≤30 字）",
      "factor_type": "内部/外部",
      "factor": "具体因素（如 风控阈值上调 / LPR 下行 / 季节性 / 营销节奏）",
      "impact_path": "原因 → 传导环节 → 结果（≥30 字，必须有清晰因果链）",
      "evidence": "证据或来源（来自 RAG/政策材料，无则留空）",
      "impact_lag": "短期/中期/长期",
      "mechanism": "80-200 字详细机制说明：为什么会这样、过程链路上哪些岗位/系统受影响、量级判断"
    }}
  ]
}}

硬性要求：
1) **必须输出至少 8 条归因**（少于 8 条视为不合格）；
2) 必须覆盖每条核心发现至少一次（findings 越多归因越多）；
3) 至少 3 条内部因素 + 至少 2 条外部因素；
4) `impact_path` 与 `mechanism` 必须填写，禁止空话；
5) 不得伪造政策事实，材料未覆盖时外部归因 evidence 留空、置信度降级。
"""
        try:
            obj = llm.chat_json(prompt, system=SYSTEM_PROMPT)
            items = obj.get("attributions") or []
            ctx.attributions = [AttributionItem(**self._normalize(it)) for it in items[:16]]
        except Exception:
            ctx.attributions = self._fallback(ctx)
        return ctx

    @staticmethod
    def _normalize(it: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "phenomenon": str(it.get("phenomenon", "")),
            "factor_type": str(it.get("factor_type", "内部")),
            "factor": str(it.get("factor", "")),
            "impact_path": str(it.get("impact_path", "")),
            "evidence": it.get("evidence"),
            "impact_lag": it.get("impact_lag"),
            "mechanism": (str(it.get("mechanism")).strip() if it.get("mechanism") else None),
        }

    def _fallback(self, ctx: AnalysisContext):
        out = []
        for f in ctx.findings[:3]:
            out.append(
                AttributionItem(
                    phenomenon=f.finding,
                    factor_type="内部",
                    factor="待补充",
                    impact_path="数据维度不足，需结合业务侧补充验证",
                    impact_lag="短期",
                )
            )
        return out

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {"attributions": len(ctx.attributions)}
