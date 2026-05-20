from typing import List

from ..core.schemas import AnalysisContext
from ..core.state import jobs
from ..skills.loader import skill_registry
from .base import BaseAgent
from .analysis_agent import AnalysisAgent
from .attribution_agent import AttributionAgent
from .chart_agent import ChartAgent
from .chart_intent_agent import ChartIntentAgent
from .chart_critic_agent import ChartCriticAgent
from .data_agent import DataAgent
from .insight_agent import InsightAgent
from .outline_agent import OutlineAgent
from .plan_agent import PlanAgent
from .policy_agent import PolicyResearchAgent
from .qa_agent import QAAgent
from .rag_agent import RagAgent
from .slides_agent import SlidesAgent
from .writer_agent import WriterAgent


class Orchestrator:
    """串行执行多智能体管线。每步发出事件，前端通过 SSE 订阅。

    两种模式：
    - basic（基础分析）：DataAgent → PlanAgent → ChartIntentAgent → ChartAgent
      先识别「要画几张、什么类型、取哪些字段」，再严格按意图出图。
    - deep（深度分析）：完整管线（与历史逻辑一致）。
    """

    def __init__(self) -> None:
        self.basic_pipeline: List[BaseAgent] = [
            DataAgent(),
            PlanAgent(),
            ChartIntentAgent(),
            ChartAgent(),
        ]
        self.deep_pipeline: List[BaseAgent] = [
            DataAgent(),
            PlanAgent(),
            RagAgent(),
            PolicyResearchAgent(),
            AnalysisAgent(),
            ChartAgent(),
            ChartCriticAgent(),
            AttributionAgent(),
            InsightAgent(),
            OutlineAgent(),
            WriterAgent(),
            SlidesAgent(),
            QAAgent(),
        ]

    def _pipeline_for(self, ctx: AnalysisContext) -> List[BaseAgent]:
        mode = (getattr(ctx, "analysis_mode", None) or "deep").strip().lower()
        return self.basic_pipeline if mode == "basic" else self.deep_pipeline

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        pipeline = self._pipeline_for(ctx)
        mode_label = "基础分析" if (ctx.analysis_mode or "").lower() == "basic" else "深度分析"
        await jobs.emit(
            ctx.job_id, "pipeline", "running",
            f"{mode_label}管线启动",
            {"steps": [a.name for a in pipeline], "analysis_mode": ctx.analysis_mode},
        )
        skill = skill_registry.get(ctx.skill_id) or skill_registry.default()
        if skill and (ctx.analysis_mode or "deep").lower() == "deep":
            ctx.skill_id = skill.id
            ctx.skill_prompt = skill.body
            await jobs.emit(ctx.job_id, "pipeline", "running", f"加载 Skill：{skill.id}")
        try:
            for agent in pipeline:
                ctx = await agent(ctx)
            extra = {"pptx": ctx.pptx_path} if ctx.pptx_path else {"charts": len(ctx.charts)}
            await jobs.emit(ctx.job_id, "pipeline", "completed", f"{mode_label}完成", extra)
        except Exception as e:
            await jobs.emit(ctx.job_id, "pipeline", "failed", f"管线失败：{e}")
            raise
        return ctx


orchestrator = Orchestrator()
