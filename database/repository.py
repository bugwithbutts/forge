from sqlalchemy import select
from sqlalchemy.orm import Session, defer

from database.create_tables import ChunkModel


class ChunkRepository:
    def __init__(self, session: Session):
        self.session = session

    def get_chunks(self, *, include_embeddings: bool = True):
        statement = select(ChunkModel).order_by(ChunkModel.id)
        if not include_embeddings:
            statement = statement.options(defer(ChunkModel.embedding))
        return self.session.scalars(statement).all()

    def vector_search_with_scores(
        self, query_embedding: list[float], top_k: int = 5,
    ) -> list[tuple[ChunkModel, float]]:
        """Вернуть чанки с оценкой косинусной близости."""
        if top_k <= 0:
            return []

        distance = ChunkModel.embedding.cosine_distance(query_embedding)
        statement = (
            select(ChunkModel, (1 - distance).label("score"))
            .options(defer(ChunkModel.embedding))
            .order_by(distance, ChunkModel.id)
            .limit(top_k)
        )
        return [(chunk, float(score)) for chunk, score in self.session.execute(statement)]
