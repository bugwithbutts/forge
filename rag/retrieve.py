from __future__ import annotations

from collections.abc import Iterable

from rag.config import RAGConfig
from rag.index.bm25 import BM25Retriever
from rag.index.contracts import Retriever
from rag.index.hybrid import HybridRetriever
from rag.ingest.schema import Chunk


def build_retrievers(
    chunks: Iterable[Chunk],
    config: RAGConfig,
    *,
    dense_retriever: Retriever | None = None,
) -> dict[str, object]:


    chunk_list = list(chunks)

    retrievers = {}

    bm25 = BM25Retriever.from_chunks(chunk_list)
    retrievers["bm25"] = bm25

    if config.use_dense:
        if dense_retriever is None:
            raise ValueError("Для dense-поиска требуется передать dense_retriever")
        retrievers["dense"] = dense_retriever

    if config.use_hybrid and config.use_dense:
        retrievers["hybrid"] = HybridRetriever(
            bm25_retriever=bm25,
            dense_retriever=retrievers["dense"],
            score_mode=config.hybrid_score_mode,
            bm25_scale=config.hybrid_bm25_scale,
            w_bm25=config.hybrid_w_bm25,
            w_dense=config.hybrid_w_dense,
        )

    return retrievers
