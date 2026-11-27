from dataclasses import dataclass

import httpx

from rag.embeddings.embedders import ExternalEmbeddings
from rag.rerankers.reranker import ExternalReranker, Reranker


@dataclass
class RAGConfig:
    # Чанкер
    chunk_size: int = 600
    chunk_overlap: int = 20

    # Удалённые API эмбеддингов и реранкера.
    client: httpx.Client | None = None
    batch_size: int = 32

    # Поиск RAG
    retrieval_type: str = "hybrid"  # "bm25", "dense" или "hybrid"
    top_k: int = 20
    use_reranker: bool = True

    # Индексы
    use_faiss: bool = True
    use_dense: bool = True
    use_hybrid: bool = True
    hybrid_score_mode: str = "score"
    hybrid_bm25_scale: float = 8.0
    hybrid_w_bm25: float = 0.5
    hybrid_w_dense: float = 0.5

    # Фильтрация чанков
    min_chunk_chars: int = 0
    max_chunk_chars: int = 10000

    n_reranks: int = 4

    # CSV для первичного импорта в PostgreSQL. Путь относительно корня проекта или абсолютный.
    chunks_csv_path: str = "dataset/merged.csv"

    def __post_init__(self) -> None:
        if self.client is None:
            self.client = httpx.Client(timeout=120)
        self.embedder = ExternalEmbeddings(self.client)
        self.reranker = (
            ExternalReranker(self) if self.use_reranker else Reranker(self)
        )
