from __future__ import annotations

from typing import TYPE_CHECKING

from script.embeddings import rerank

if TYPE_CHECKING:
    from rag.config import RAGConfig


class Reranker:
    """Заглушка: возвращает исходный порядок без вызова API."""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config

    def rerank(self, query: str, texts: list[str]) -> list[int]:
        return list(range(len(texts)))


class ExternalReranker:
    """Реранкинг через API."""

    def __init__(self, config: RAGConfig) -> None:
        self.config = config

    def rerank(self, query: str, texts: list[str]) -> list[int]:
        return rerank(self.config.client, query, texts, self.config.n_reranks)
