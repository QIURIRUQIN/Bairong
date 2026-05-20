from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from ..core.schemas import AnalysisContext
from ..core.state import jobs


class BaseAgent(ABC):
    """所有 Agent 的基类。子类只需实现 run(ctx) -> ctx。"""

    name: str = "agent"
    description: str = ""

    async def __call__(self, ctx: AnalysisContext) -> AnalysisContext:
        await jobs.emit(ctx.job_id, self.name, "running", f"{self.name} 开始")
        try:
            ctx = await self.run(ctx)
            await jobs.emit(ctx.job_id, self.name, "completed", f"{self.name} 完成", self._artifact(ctx))
            return ctx
        except Exception as e:
            await jobs.emit(ctx.job_id, self.name, "failed", f"{self.name} 失败：{e}")
            raise

    @abstractmethod
    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        ...

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {}
