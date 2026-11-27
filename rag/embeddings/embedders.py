from __future__ import annotations

import numpy as np

from script.embeddings import embeddings


class ExternalEmbeddings:
    """Эмбеддинги черезAPI."""

    def __init__(self, client):
        self.client = client

    def encode_passages(self, texts) -> np.ndarray:
        return np.asarray(embeddings(self.client, texts), dtype=np.float32)

    def encode_queries(self, texts) -> np.ndarray:
        return np.asarray(embeddings(self.client, texts), dtype=np.float32)
