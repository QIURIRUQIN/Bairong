from typing import Any, Dict

from ..core.schemas import AnalysisContext
from .base import BaseAgent


class QAAgent(BaseAgent):
    name = "qa"
    description = "按 Skill 自检清单做质量校验。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        report = {
            "has_findings": len(ctx.findings) > 0,
            "has_trend_view": any((f.trend or {}).get("mom") or (f.trend or {}).get("yoy") for f in ctx.findings),
            "has_cross_dimension": any(f.dimension and "×" in (f.dimension or "") for f in ctx.findings),
            "separates_internal_external": (
                any(a.factor_type == "内部" for a in ctx.attributions)
                and any(a.factor_type != "内部" for a in ctx.attributions)
            ),
            "has_recommendations": len(ctx.recommendations) >= 3,
            "has_outline": ctx.outline is not None and len(ctx.outline.slides) >= 4,
            "has_pptx": bool(ctx.pptx_path),
        }
        report["passed"] = sum(1 for v in report.values() if v is True)
        report["total_checks"] = len(report) - 1
        ctx.qa_report = report
        return ctx

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return ctx.qa_report or {}
