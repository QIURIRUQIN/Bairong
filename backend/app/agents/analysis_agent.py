import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from ..core.config import settings
from ..core.llm import llm
from ..core.schemas import AnalysisContext, Finding
from . import analytics_library as al
from .base import BaseAgent
from .data_utils import smart_read


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """你是信贷业务的高级数据分析顾问，面向甲方管理层提供高质量分析报告。

请基于给定的主题、数据概览、**统计算子的硬计算结果**与可选RAG材料，
从「指标诊断 / 趋势（环比同比） / 多维交叉 / 结构变化 / 风险信号 / 客群行为 / 渠道质量 / 政策影响」八个角度，
产出**至少 12 条**高质量发现，每条发现必须做到：

1) `finding`：一句话点出现象（≤40 字），结论先行；
2) `detail`：**150-300 字的深度解读**，包含数据指向、对比基准、变化幅度、可能机制、对业务的影响。不可空洞；
3) `business_implication`：**60-120 字的业务含义**，直接告诉管理层「这意味着什么、要不要管、由谁管」；
4) `evidence`：尽量给出 1-3 个量化指标（值/占比/区间）；
5) `trend`：环比/同比变化（mom/yoy），无数据时给定性描述；
6) `confidence`：高/中/低（缺数据时降级）。

【红线】涉及具体数字时必须**严格引用**「统计算子结果」中的真实数值，不得编造。
若需要的指标算子未提供，明确写「待补充测算」并把 confidence 降为「中」或「低」。
所有结论必须务实，区分确定性结论与初步推断。严禁套话、口号、堆叠形容词。
"""


class AnalysisAgent(BaseAgent):
    name = "analysis"
    description = "信贷指标诊断、趋势(MoM/YoY)、多维交叉、结构性变化分析。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        # 1) 先跑统计算子（不依赖 LLM），把硬数字沉淀下来
        analytics_results = self._run_analytics(ctx)
        # 把算子产出的"成句发现"挂到 ctx，供 writer/critic 复用
        ctx.analytics_results = analytics_results

        if not llm.available:
            # LLM 不可用时，直接用算子产出的硬发现兜底
            ctx.findings = self._findings_from_analytics(analytics_results) or self._fallback_findings(ctx)
            return ctx

        prompt = self._build_prompt(ctx, analytics_results)
        try:
            obj = llm.chat_json(prompt, system=SYSTEM_PROMPT)
        except Exception:
            ctx.findings = self._findings_from_analytics(analytics_results) or self._fallback_findings(ctx)
            return ctx

        items = obj.get("findings") or []
        ctx.findings = []
        for i, it in enumerate(items[:14]):
            finding_text = str(it.get("finding", "")).strip()
            if not finding_text:
                continue
            ctx.findings.append(
                Finding(
                    id=f"F{i+1}",
                    finding=finding_text,
                    dimension=it.get("dimension"),
                    evidence=it.get("evidence") or {},
                    trend=it.get("trend") or {},
                    confidence=str(it.get("confidence", "中")),
                    detail=(str(it.get("detail")).strip() if it.get("detail") else None),
                    business_implication=(
                        str(it.get("business_implication")).strip()
                        if it.get("business_implication") else None
                    ),
                )
            )
        if not ctx.findings:
            ctx.findings = self._fallback_findings(ctx)
        return ctx

    def _build_prompt(self, ctx: AnalysisContext, analytics_results: List[Dict[str, Any]]) -> str:
        skill_block = f"\n[Skill 指南]\n{ctx.skill_prompt}\n" if ctx.skill_prompt else ""
        data_block = json.dumps(ctx.data_summary or {"available": False}, ensure_ascii=False)[:5000]
        rag_text = self._rag_text(ctx)
        analytics_block = self._format_analytics_for_prompt(analytics_results)
        # 数据字典：把列名 → 业务释义喂给 LLM。它必须用业务语义而不是裸字段名。
        dict_block = ""
        if ctx.data_dictionary:
            dd_items = list(ctx.data_dictionary.items())[:60]
            dict_block = (
                "[数据字典（列名 → 业务含义；分析时必须用业务语义而非裸字段）]\n"
                + "\n".join(f"- {k}: {v}" for k, v in dd_items) + "\n"
            )
        # 多轮对话历史：把用户在对话框里说过的诉求带给 LLM
        from .prompt_utils import format_conversation_block
        convo_block = format_conversation_block(
            ctx.conversation_history,
            title="用户对话历史（用于推断分析重点，必须满足其中显式提出的具体要求）",
        )
        if convo_block:
            convo_block = convo_block + "\n"
        return f"""
{skill_block}
[主题] {ctx.topic}
[受众] {ctx.audience or "管理层"}
[时间口径] {ctx.time_range or "未指定"}
[业务说明] {ctx.extra_instructions or "（无）"}
{convo_block}[数据概览] {data_block}
{dict_block}[统计算子的硬计算结果（必须引用其中的真实数字）]
{analytics_block}
[参考材料]
{rag_text}

请输出严格 JSON：
{{
  "findings": [
    {{
      "finding": "一句话点出现象（≤40 字，结论先行）",
      "dimension": "维度（如 客群×渠道 / 时间趋势 / 结构变化 / 风险信号 等）",
      "evidence": {{"指标A": "值或区间", "占比": "百分比", "样本": "覆盖范围"}},
      "trend": {{"mom": "环比变化描述", "yoy": "同比变化描述"}},
      "confidence": "高/中/低",
      "detail": "150-300 字深度解读：数据指向 + 对比基准 + 变化幅度 + 可能机制 + 业务影响。不可空泛。",
      "business_implication": "60-120 字业务含义：是机会还是风险、对哪类指标/客群影响最大、要不要立即管。"
    }}
  ]
}}

硬性要求：
1) **必须输出至少 12 条 findings**（少于 12 条视为不合格）；
2) 必须覆盖：
   - 时间趋势（环比/同比）≥ 2 条
   - 多维交叉（如 客群×渠道、产品×区域）≥ 2 条
   - 结构性变化（占比/集中度变化）≥ 2 条
   - 风险信号（不良/逾期/异常）≥ 1 条
   - 客群行为或产品质量 ≥ 1 条
3) 严禁编造未在数据/材料中体现的精确数值；缺数据时给定性描述并降级置信度；
4) `detail` 与 `business_implication` 必须填写，不可省略，不可空字符串；
5) 表达必须具体、可证伪，禁止"较好"/"良好"/"持续优化"之类空话。
"""

    def _rag_text(self, ctx: AnalysisContext) -> str:
        if not ctx.rag_chunks:
            return "（未提供RAG材料）"
        lines = []
        for c in ctx.rag_chunks[:6]:
            lines.append(f"- [{c.get('category')}] {c.get('title')} :: {c.get('text','')[:300]}")
        return "\n".join(lines)

    def _fallback_findings(self, ctx: AnalysisContext):
        return [
            Finding(
                id="F1",
                finding=f"{ctx.topic} 整体趋势需结合MoM/YoY进一步定量验证。",
                dimension="时间趋势",
                trend={"mom": "待补充", "yoy": "待补充"},
                confidence="低",
            ),
            Finding(
                id="F2",
                finding="客群×渠道维度可能存在结构性差异，建议交叉拆解。",
                dimension="客群×渠道",
                confidence="低",
            ),
            Finding(
                id="F3",
                finding="规模与结构变化需分别归因，避免被总量增长掩盖结构性问题。",
                dimension="结构变化",
                confidence="低",
            ),
        ]

    # ── 统计算子集成（杜绝 LLM 编造数字）─────────────────────────

    def _run_analytics(self, ctx: AnalysisContext) -> List[Dict[str, Any]]:
        """跑统计算子，返回硬计算结果列表。失败则返回空列表。"""
        try:
            if not ctx.data_path:
                return []
            full = Path(settings.UPLOAD_DIR) / ctx.data_path
            if not full.exists():
                return []
            df = smart_read(full)
            if df is None or df.empty:
                return []
            field_roles: Dict[str, List[str]] = {}
            if ctx.data_summary and isinstance(ctx.data_summary.get("field_roles"), dict):
                field_roles = ctx.data_summary["field_roles"]
            results = al.auto_run(df, field_roles, max_results=8)
            logger.info("analytics_library produced %d results", len(results))
            return results
        except Exception as e:
            logger.warning("analytics_library run failed: %s", e)
            return []

    @staticmethod
    def _format_analytics_for_prompt(results: List[Dict[str, Any]]) -> str:
        if not results:
            return "（未运行算子或数据不足，仅基于数据概览进行定性分析；具体数字请标注「待补充测算」并降低置信度）"
        lines: List[str] = []
        for i, r in enumerate(results, 1):
            strategy = r.get("strategy", "?")
            metric = r.get("metric", "?")
            stats = r.get("stats", {})
            lines.append(f"\n=== 算子 #{i}: {strategy}（指标={metric}）===")
            if stats:
                lines.append(f"  关键统计：{json.dumps(stats, ensure_ascii=False, default=str)[:600]}")
            for ft in (r.get("findings_text") or [])[:6]:
                lines.append(f"  • {ft}")
        return "\n".join(lines)[:4500]

    def _findings_from_analytics(self, results: List[Dict[str, Any]]) -> List[Finding]:
        """LLM 不可用时，把算子产出的成句发现转成 Finding。"""
        out: List[Finding] = []
        idx = 1
        for r in results:
            if not r.get("ok"):
                continue
            strategy = r.get("strategy", "")
            metric = r.get("metric", "")
            for ft in (r.get("findings_text") or [])[:3]:
                out.append(Finding(
                    id=f"F{idx}",
                    finding=ft[:80],
                    dimension=strategy,
                    evidence={"metric": metric, **{k: v for k, v in (r.get("stats") or {}).items() if not isinstance(v, dict)}},
                    confidence="高",
                    detail=ft,
                ))
                idx += 1
        return out

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {"findings": len(ctx.findings)}
