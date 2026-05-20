from typing import Any, Dict

from ..core.schemas import AnalysisContext
from ..rag.store import knowledge_store
from .base import BaseAgent


class RagAgent(BaseAgent):
    name = "rag"
    description = "从政策与业务知识库检索与主题相关的片段，作为外部归因/参考资料。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        if not ctx.use_rag:
            ctx.rag_chunks = []
            return ctx

        query = " ".join(filter(None, [ctx.topic, ctx.extra_instructions or "", "信贷 监管 风险 归因"]))
        policy_hits = knowledge_store.search(query, top_k=5, category="policies")
        biz_hits = knowledge_store.search(query, top_k=5, category="business")
        ctx.rag_chunks = [{"category": "policies", **h} for h in policy_hits] + [
            {"category": "business", **h} for h in biz_hits
        ]
        return ctx

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {"hits": len(ctx.rag_chunks)}
