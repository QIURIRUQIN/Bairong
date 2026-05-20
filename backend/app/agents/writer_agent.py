from typing import Any, Dict

from ..core.schemas import AnalysisContext
from .base import BaseAgent


class WriterAgent(BaseAgent):
    name = "writer"
    description = "把分析结果汇总为结构化分析报告（Markdown）。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        ctx.report_markdown = self._render(ctx)
        return ctx

    def _render(self, ctx: AnalysisContext) -> str:
        lines: list[str] = []
        lines.append(f"# {ctx.topic}")
        lines.append("")

        # ============== 1. 分析目标与口径 ==============
        lines.append("## 1. 分析目标与口径")
        lines.append(f"- 受众：{ctx.audience or '管理层'}")
        lines.append(f"- 时间口径：{ctx.time_range or '未指定'}")
        if ctx.extra_instructions:
            lines.append(f"- 业务说明：{ctx.extra_instructions}")
        if ctx.data_summary and ctx.data_summary.get("available"):
            lines.append(
                f"- 数据规模：{ctx.data_summary.get('rows')} 行 × {ctx.data_summary.get('cols')} 列"
            )
            cols = ctx.data_summary.get("columns") or []
            if cols:
                col_names = [c.get("name") if isinstance(c, dict) else str(c) for c in cols[:12]]
                lines.append(f"- 关键字段：{ '、'.join([str(n) for n in col_names if n]) }")
        # 把对话框里的用户原始诉求作为「分析需求来源」摘要进来，让报告读者
        # 一眼就知道这份报告是回应了哪几条具体问题。
        user_msgs = [
            (m.get("content") or "").strip()
            for m in (ctx.conversation_history or [])
            if (m or {}).get("role") == "user"
        ]
        user_msgs = [s for s in user_msgs if s]
        if user_msgs:
            lines.append("- 用户在多轮对话中提出的分析诉求：")
            for s in user_msgs[-5:]:
                s_short = s if len(s) <= 200 else s[:200].rstrip() + "…"
                lines.append(f"  - {s_short}")

        # ============== 2. 核心发现（含深度解读） ==============
        lines.append("")
        lines.append("## 2. 核心发现")
        if not ctx.findings:
            lines.append("- 暂无（请补充数据或调整分析口径）")
        for f in ctx.findings:
            mom = (f.trend or {}).get("mom")
            yoy = (f.trend or {}).get("yoy")
            tail = []
            if mom:
                tail.append(f"环比：{mom}")
            if yoy:
                tail.append(f"同比：{yoy}")
            tail_str = f"（{'; '.join(tail)}）" if tail else ""
            lines.append("")
            lines.append(
                f"### {f.id}. {f.finding} *[置信度：{f.confidence}]*"
            )
            if f.dimension:
                lines.append(f"- 维度：{f.dimension}{tail_str}")
            elif tail_str:
                lines.append(f"- 趋势：{tail_str.strip('（）')}")
            if f.evidence:
                ev_pairs = [f"{k}={v}" for k, v in (f.evidence or {}).items() if v not in (None, "")]
                if ev_pairs:
                    lines.append(f"- 量化证据：{ '；'.join(ev_pairs[:6]) }")
            if f.detail:
                lines.append("")
                lines.append(f"{f.detail}")
            if f.business_implication:
                lines.append("")
                lines.append(f"> **业务含义**：{f.business_implication}")

        # ============== 3. 归因分析 ==============
        lines.append("")
        lines.append("## 3. 归因分析")
        internal = [a for a in ctx.attributions if a.factor_type == "内部"]
        external = [a for a in ctx.attributions if a.factor_type != "内部"]

        lines.append("")
        lines.append("### 3.1 内部因素")
        if not internal:
            lines.append("- 暂无")
        for a in internal:
            lines.append(
                f"- **{a.factor}** ← {a.phenomenon}（{a.impact_lag or '时滞未定'}）"
            )
            lines.append(f"  - 影响路径：{a.impact_path}")
            if a.mechanism:
                lines.append(f"  - 机制说明：{a.mechanism}")

        lines.append("")
        lines.append("### 3.2 外部因素（含监管）")
        if not external:
            lines.append("- 暂无")
        for a in external:
            ev = f"，证据：{a.evidence}" if a.evidence else ""
            lines.append(
                f"- **{a.factor}** ← {a.phenomenon}{ev}（{a.impact_lag or '时滞未定'}）"
            )
            lines.append(f"  - 影响路径：{a.impact_path}")
            if a.mechanism:
                lines.append(f"  - 机制说明：{a.mechanism}")

        # ============== 4. 政策研究（如有） ==============
        if ctx.policy_research:
            lines.append("")
            lines.append("## 4. 政策与监管研究")
            for i, p in enumerate(ctx.policy_research, start=1):
                src = p.source or (p.url or "未知来源")
                date = f"｜{p.date}" if p.date else ""
                lines.append("")
                lines.append(f"### 4.{i} {p.title}  *[相关性：{p.relevance}]*")
                lines.append(f"- 来源：{src}{date}")
                if p.url:
                    lines.append(f"- 链接：{p.url}")
                if p.summary:
                    lines.append(f"- 摘要：{p.summary}")
                if p.impact:
                    lines.append(f"- 对本主题影响：{p.impact}")

            section_id = 5
        else:
            section_id = 4

        # ============== 5/4. 业务建议 ==============
        lines.append("")
        lines.append(f"## {section_id}. 业务建议")
        if not ctx.recommendations:
            lines.append("- 暂无")
        for i, r in enumerate(ctx.recommendations, start=1):
            risk = f"，风险/前提：{r.risk_or_prereq}" if r.risk_or_prereq else ""
            tline = f"，时间窗：{r.timeline}" if getattr(r, "timeline", None) else ""
            lines.append("")
            lines.append(
                f"### {section_id}.{i} [{r.priority}] {r.title}"
            )
            lines.append(f"- 目标指标：{r.target_metric}")
            lines.append(f"- 执行动作：{r.action}")
            lines.append(f"- 预期收益：{r.expected_benefit}{tline}{risk}")
            if getattr(r, "rationale", None):
                lines.append("")
                lines.append(f"{r.rationale}")

        # ============== 图表索引 ==============
        if ctx.charts:
            lines.append("")
            lines.append(f"## {section_id + 1}. 图表清单")
            for c in ctx.charts:
                kind = f"[{c.chart_type}]"
                ins = f" — {c.insight}" if c.insight else ""
                lines.append(f"- **{c.id}** {kind} {c.title}{ins}")

        # ============== 参考资料 ==============
        if ctx.rag_chunks:
            lines.append("")
            lines.append(f"## {section_id + 2}. 参考资料（RAG 命中）")
            for c in ctx.rag_chunks[:8]:
                lines.append(
                    f"- [{c.get('category')}] {c.get('title')}（{c.get('source')}）"
                )

        return "\n".join(lines)

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {"report_chars": len(ctx.report_markdown or "")}
