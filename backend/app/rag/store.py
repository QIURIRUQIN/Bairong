import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.config import settings
from .ingest import chunk_text, read_file_to_text


os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_DISABLED", "True")
os.environ.setdefault("POSTHOG_DISABLED", "true")
logging.getLogger("chromadb.telemetry").setLevel(logging.ERROR)
logging.getLogger("posthog").setLevel(logging.ERROR)

logger = logging.getLogger(__name__)


class KnowledgeStore:
    """
    RAG 知识库统一封装：
    - 默认使用 ChromaDB + sentence-transformers（多语言嵌入）。
    - 启动时若嵌入模型不可用，自动降级为关键词检索（不阻塞系统启动）。
    - 支持后续替换实现（只要保留 add_document / search / list_documents 接口）。
    """

    def __init__(self) -> None:
        self.collection_name = "credit_kb"
        self._chroma = None
        self._collection = None
        self._embed_fn = None
        self._docs_meta: Dict[str, Dict[str, Any]] = {}
        self._fallback_chunks: List[Dict[str, Any]] = []
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._chroma = chromadb.PersistentClient(
                path=settings.CHROMA_DIR,
                settings=ChromaSettings(anonymized_telemetry=False),
            )

            embed_fn = None
            if settings.USE_LOCAL_EMBEDDING:
                try:
                    from chromadb.utils import embedding_functions

                    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                        model_name=settings.EMBEDDING_MODEL
                    )
                except Exception as e:
                    logger.warning("本地嵌入模型加载失败，将退化为关键词模式: %s", e)
                    embed_fn = None

            self._embed_fn = embed_fn
            self._collection = self._chroma.get_or_create_collection(
                name=self.collection_name,
                embedding_function=embed_fn,
            )
        except Exception as e:
            logger.warning("Chroma 初始化失败，将使用纯内存关键词检索：%s", e)
            self._chroma = None
            self._collection = None

    @property
    def backend(self) -> str:
        if self._collection is not None and self._embed_fn is not None:
            return "chroma+embedding"
        if self._collection is not None:
            return "chroma+keyword"
        return "memory+keyword"

    def add_document(
        self,
        file_path: str,
        title: Optional[str] = None,
        category: str = "policies",
    ) -> Dict[str, Any]:
        path = Path(file_path)
        text = read_file_to_text(path)
        chunks = chunk_text(text)
        doc_id = uuid.uuid4().hex[:12]
        title = title or path.stem
        meta_base = {
            "doc_id": doc_id,
            "title": title,
            "source": path.name,
            "category": category,
            "created_at": time.time(),
            "chunks": len(chunks),
        }

        if self._collection is not None:
            ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
            metas = [
                {"doc_id": doc_id, "title": title, "source": path.name, "category": category, "chunk_idx": i}
                for i in range(len(chunks))
            ]
            if chunks:
                self._collection.add(ids=ids, documents=chunks, metadatas=metas)
        else:
            for i, c in enumerate(chunks):
                self._fallback_chunks.append(
                    {
                        "doc_id": doc_id,
                        "chunk_idx": i,
                        "title": title,
                        "source": path.name,
                        "category": category,
                        "text": c,
                    }
                )

        self._docs_meta[doc_id] = meta_base
        return meta_base

    def list_documents(self) -> List[Dict[str, Any]]:
        if self._docs_meta:
            return sorted(self._docs_meta.values(), key=lambda d: -d["created_at"])
        if self._collection is not None:
            try:
                got = self._collection.get(include=["metadatas"])
            except Exception:
                return []
            seen: Dict[str, Dict[str, Any]] = {}
            for m in got.get("metadatas", []) or []:
                if not m:
                    continue
                doc_id = m.get("doc_id", "unknown")
                if doc_id not in seen:
                    seen[doc_id] = {
                        "doc_id": doc_id,
                        "title": m.get("title", ""),
                        "source": m.get("source", ""),
                        "category": m.get("category", ""),
                        "chunks": 0,
                        "created_at": 0.0,
                    }
                seen[doc_id]["chunks"] += 1
            return list(seen.values())
        return []

    def search(self, query: str, top_k: int = 5, category: Optional[str] = None) -> List[Dict[str, Any]]:
        if not query.strip():
            return []
        if self._collection is not None:
            try:
                where = {"category": category} if category else None
                res = self._collection.query(query_texts=[query], n_results=top_k, where=where)
                docs = (res.get("documents") or [[]])[0]
                metas = (res.get("metadatas") or [[]])[0]
                dists = (res.get("distances") or [[None] * len(docs)])[0]
                out = []
                for d, m, dist in zip(docs, metas, dists):
                    out.append(
                        {
                            "text": d,
                            "title": (m or {}).get("title"),
                            "source": (m or {}).get("source"),
                            "category": (m or {}).get("category"),
                            "score": (1 - dist) if isinstance(dist, (int, float)) else None,
                        }
                    )
                return out
            except Exception as e:
                logger.warning("Chroma 检索失败，退化为关键词检索：%s", e)

        kws = [k for k in query.split() if k.strip()] or [query]

        def score(text: str) -> int:
            return sum(text.count(k) for k in kws)

        ranked = sorted(
            (c for c in self._fallback_chunks if (not category or c["category"] == category)),
            key=lambda c: -score(c["text"]),
        )[:top_k]
        return [
            {
                "text": c["text"],
                "title": c["title"],
                "source": c["source"],
                "category": c["category"],
                "score": score(c["text"]),
            }
            for c in ranked
        ]


knowledge_store = KnowledgeStore()
