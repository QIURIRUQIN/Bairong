import json
from typing import Any, Dict

from ..core.llm import llm
from ..core.schemas import AnalysisContext, Recommendation
from .base import BaseAgent


SYSTEM_PROMPT = """你是面向甲方管理层的资深咨询顾问。
请基于关键发现与归因结论，输出**至少 8 条**可执行业务建议。每条建议必须做到：

1) `title`：动词开头、≤16 字（如「下调高风险客群利率上浮幅度」）；
2) `target_metric`：明确受影响的核心指标（不良率/放款量/客户ARPU/新客获客成本等），可多个；
3) `action`：3-5 句具体动作描述，包含主要执行环节（系统配置/审批策略/产品包装/营销脚本等）；
4) `rationale`：100-200 字论证，说明「为什么这么做、对应哪条 finding/归因、为什么有效」；
5) `expected_benefit`：尽量给量化预期（指标变动幅度、绝对值、时间窗），无法量化时给定性说明 + 评估方式；
6) `risk_or_prereq`：明确风险点或前提条件；
7) `timeline`：落地时间窗口（如「1 个月内试点」「Q3 全量」）；
8) `priority`：高/中/低。

要求覆盖维度：风险管控、客户运营、产品策略、渠道质量、技术/数据、组织流程，每条建议尽量从不同维度切入。
严禁堆叠口号；严禁重复同一指标的建议；动词必须清晰可执行。
"""


class InsightAgent(BaseAgent):
    name = "insight"
    description = "提炼可执行业务建议（目标指标/动作/收益/风险/优先级）。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        if not llm.available:
            ctx.recommendations = self._fallback()
            return ctx

        f_block = "\n".join(f"- {f.id}: {f.finding}" for f in ctx.findings)
        a_block = "\n".join(
            f"- [{a.factor_type}] {a.phenomenon} -> {a.factor}：{a.impact_path}"
            for a in ctx.attributions
        )
        from .prompt_utils import format_conversation_block
        convo_block = format_conversation_block(
            ctx.conversation_history,
            title="用户对话历史（推断用户最关心的业务杠杆，让建议贴合其语境）",
        )
        if convo_block:
            convo_block = convo_block + "\n"
        prompt = f"""
[主题] {ctx.topic}
{convo_block}[关键发现]
{f_block}
[归因]
{a_block}

请输出严格 JSON：
{{
  "recommendations": [
    {{
      "title": "建议标题（动词开头，≤16 字）",
      "target_metric": "目标指标（如 不良率/件均放款/复贷率/客户ARPU）",
      "action": "3-5 句具体动作（系统配置/审批策略/产品包装/营销脚本/数据补齐 等）",
      "rationale": "100-200 字论证：对应哪条 finding/归因，为什么这么做，预期机制是什么",
      "expected_benefit": "量化或半量化预期（如 不良率 -0.3pct / Q3 复贷率 +5%）",
      "risk_or_prereq": "风险或前提（如 需先升级反欺诈模型）",
      "timeline": "落地时间窗（如 1 个月内试点 / Q3 全量）",
      "priority": "高/中/低"
    }}
  ]
}}

硬性要求：
1) **必须输出至少 8 条建议**（少于 8 条视为不合格）；
2) 至少覆盖 4 个不同维度：风险管控 / 客户运营 / 产品策略 / 渠道质量 / 技术与数据 / 组织流程；
3) 同一指标下避免完全重复，可以从不同杠杆出发；
4) 动词必须清晰：调整/扩展/收紧/试点/复盘/上线/下线/重构/对齐 等；
5) `rationale` 与 `timeline` 必须填写，禁止为空。
"""
        try:
            obj = llm.chat_json(prompt, system=SYSTEM_PROMPT)
            items = obj.get("recommendations") or []
            ctx.recommendations = [Recommendation(**self._normalize(it)) for it in items[:10]]
        except Exception:
            ctx.recommendations = self._fallback()
        return ctx

    @staticmethod
    def _normalize(it: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "title": str(it.get("title", "建议")),
            "target_metric": str(it.get("target_metric", "")),
            "action": str(it.get("action", "")),
            "expected_benefit": str(it.get("expected_benefit", "")),
            "risk_or_prereq": it.get("risk_or_prereq"),
            "priority": str(it.get("priority", "中")),
            "rationale": (str(it.get("rationale")).strip() if it.get("rationale") else None),
            "timeline": (str(it.get("timeline")).strip() if it.get("timeline") else None),
        }

    def _fallback(self):
        return [
            Recommendation(title="复盘核心指标口径", target_metric="数据可用性", action="对齐口径并补齐缺失字段", expected_benefit="为后续归因提供高质量基础", priority="高"),
            Recommendation(title="加强多维交叉视角", target_metric="结构性洞察", action="按客群×渠道×产品分层复盘", expected_benefit="识别结构性差异", priority="中"),
            Recommendation(title="纳入监管动态跟踪", target_metric="外部归因", action="建立监管动态月度跟踪机制", expected_benefit="减少政策冲击的盲点", priority="中"),
        ]

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {"recommendations": len(ctx.recommendations)}
