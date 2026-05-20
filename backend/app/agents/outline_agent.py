from typing import Any, Dict, List, Optional

from ..core.llm import llm
from ..core.schemas import AnalysisContext, Outline
from .base import BaseAgent


SYSTEM_PROMPT = """你是商业汇报材料专家。
请按「封面 / 目标与口径 / 数据画像 / 核心发现（多页） / 归因拆解（内部+外部各 1-2 页） / 政策与监管 / 业务建议（多页） / 风险与假设 / 落地节奏 / 总结与下一步」的顺序生成 PPT 大纲。

写作要求：
1) 单页一个核心信息点，结论先行；
2) 每页 bullets **5-8 条**，单条 18-30 字（不要过短）；
3) 当存在图表时，请在合适页面引用 chart_id（**仅可引用我提供的 id**）；
4) 充分发挥页数额度，不要把所有 finding 挤在一页，可以分多页展开；
5) 表达朴实，禁止口号化、禁止表面化形容词。
"""


class OutlineAgent(BaseAgent):
    name = "outline"
    description = "生成PPT大纲（结构化页面定义，含图表插槽）。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        if llm.available:
            try:
                outline = self._llm_outline(ctx)
                self._auto_assign_charts(outline, ctx)
                ctx.outline = outline
                return ctx
            except Exception:
                pass
        ctx.outline = self._template_outline(ctx)
        return ctx

    def _llm_outline(self, ctx: AnalysisContext) -> Outline:
        f_block = "\n".join(f"- {f.id}: {f.finding}" for f in ctx.findings)
        a_block = "\n".join(
            f"- [{a.factor_type}] {a.phenomenon} -> {a.factor}" for a in ctx.attributions
        )
        r_block = "\n".join(f"- {r.title}（{r.priority}）" for r in ctx.recommendations)
        c_block = "\n".join(
            f"- {c.id}: {c.title} ({c.chart_type}) — {c.description}" for c in ctx.charts
        ) or "（无图表）"
        from .prompt_utils import format_conversation_block
        convo_block = format_conversation_block(
            ctx.conversation_history,
            title="用户对话历史（推断 PPT 章节侧重，必须呼应其中显式提出的子任务）",
        )
        if convo_block:
            convo_block = convo_block + "\n"

        prompt = f"""
[主题] {ctx.topic}
[受众] {ctx.audience or "管理层"}
[期望页数] {ctx.slide_count}
{convo_block}[发现]
{f_block}
[归因]
{a_block}
[建议]
{r_block}
[可用图表]
{c_block}

输出严格 JSON：
{{
  "title": "PPT标题",
  "subtitle": "副标题",
  "slides": [
    {{
      "type": "title|content|two_column|chart|summary",
      "title": "页标题",
      "core_message": "本页核心信息(一句话)",
      "bullets": ["要点1","要点2","要点3"],
      "chart_id": "可选，仅可引用 [可用图表] 列表中的id；不引用就留空字符串",
      "speaker_note": "可选说明"
    }}
  ]
}}
约束：
1) 第一页 type=title，最后一页 type=summary；
2) 每页 bullets **5-8 条**，单条 18-30 字（信息量更足）；
3) 趋势/结构/交叉相关的页面**必须引用对应图表**（chart_id 必须来自 [可用图表] 列表）；
4) 核心发现可以拆 2-3 页（按维度聚类）；建议同样可以拆 2-3 页（按优先级或维度）；
5) 在建议页给出优先级与时间窗；
6) 总页数尽量贴近 {ctx.slide_count}，不少于 {max(8, ctx.slide_count)} 页；
7) 充分利用图表：如果可用图表 ≥ 6 张，至少创建 4 个 chart 类型 slide。
"""
        obj = llm.chat_json(prompt, system=SYSTEM_PROMPT)
        return Outline(
            title=str(obj.get("title", ctx.topic)),
            subtitle=obj.get("subtitle"),
            slides=list(obj.get("slides") or []),
        )

    def _auto_assign_charts(self, outline: Outline, ctx: AnalysisContext) -> None:
        """对没引用图表的页面，按 chart_type 做关键词兜底匹配；剩余图表自动追加新页。"""
        if not ctx.charts:
            return
        valid_ids = {c.id for c in ctx.charts}
        used = {s.get("chart_id") for s in outline.slides if s.get("chart_id") in valid_ids}
        unused = [c for c in ctx.charts if c.id not in used]
        if not unused:
            return

        type_keywords = {
            "line": ["趋势", "时间", "环比", "同比"],
            "bar": ["维度", "对比", "Top", "分布"],
            "grouped_bar": ["交叉", "对比"],
            "pie": ["结构", "占比"],
        }
        for slide in outline.slides:
            if slide.get("chart_id") in valid_ids:
                continue
            text = str(slide.get("title", "")) + str(slide.get("core_message", ""))
            for c in list(unused):
                kws = type_keywords.get(c.chart_type, [])
                if any(kw in text for kw in kws):
                    slide["chart_id"] = c.id
                    unused.remove(c)
                    break

        for c in unused:
            insert_at = max(2, len(outline.slides) - 2)
            outline.slides.insert(insert_at, {
                "type": "chart",
                "title": c.title,
                "core_message": c.description or c.title,
                "bullets": [c.insight] if c.insight else [],
                "chart_id": c.id,
            })

    def _template_outline(self, ctx: AnalysisContext) -> Outline:
        charts_by_type = {c.chart_type: c for c in ctx.charts}
        slides: List[Dict[str, Any]] = []
        slides.append({"type": "title", "title": ctx.topic, "core_message": "汇报主题", "bullets": [ctx.topic]})
        slides.append({
            "type": "content",
            "title": "分析目标与数据口径",
            "core_message": "明确目标、范围、口径与时间区间",
            "bullets": [
                f"主题：{ctx.topic}",
                f"受众：{ctx.audience or '管理层'}",
                f"时间口径：{ctx.time_range or '未指定'}",
            ],
        })
        slides.append({
            "type": "content",
            "title": "核心发现",
            "core_message": "现象与异常一览",
            "bullets": [f.finding for f in ctx.findings[:5]] or ["待补充"],
        })

        if "line" in charts_by_type:
            c = charts_by_type["line"]
            slides.append({"type": "chart", "title": c.title, "core_message": c.description, "bullets": [], "chart_id": c.id})
        if "grouped_bar" in charts_by_type:
            c = charts_by_type["grouped_bar"]
            slides.append({"type": "chart", "title": c.title, "core_message": c.description, "bullets": [], "chart_id": c.id})
        if "bar" in charts_by_type:
            c = charts_by_type["bar"]
            slides.append({"type": "chart", "title": c.title, "core_message": c.description, "bullets": [], "chart_id": c.id})
        if "pie" in charts_by_type:
            c = charts_by_type["pie"]
            slides.append({"type": "chart", "title": c.title, "core_message": c.description, "bullets": [], "chart_id": c.id})

        slides.append({
            "type": "two_column",
            "title": "归因拆解：内部 vs 外部",
            "core_message": "区分内部可控因素与外部环境因素",
            "bullets": [f"[{a.factor_type}] {a.factor}: {a.impact_path[:24]}" for a in ctx.attributions[:6]] or ["待补充"],
        })
        slides.append({
            "type": "content",
            "title": "业务建议（含优先级）",
            "core_message": "可执行、可衡量",
            "bullets": [f"[{r.priority}] {r.title}：{r.action[:18]}" for r in ctx.recommendations[:5]] or ["待补充"],
        })
        slides.append({"type": "summary", "title": "结论与下一步", "core_message": "管理层摘要", "bullets": ["复盘口径", "锁定优先级", "推进落地"]})
        return Outline(title=ctx.topic, subtitle="信贷业务分析与建议", slides=slides[: ctx.slide_count] if ctx.slide_count else slides)

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {"slides": len(ctx.outline.slides) if ctx.outline else 0}
