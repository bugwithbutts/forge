import threading

from rag.retrieve import build_retrievers
from rag.config import RAGConfig
from rag.chunker import Chunker
from rag.index.contracts import RetrievedChunk
from rag.ingest.schema import Chunk


class RAG:
    def __init__(self, config: RAGConfig):
        self.config = config
        self.chunker = Chunker(config)
        self.embedder = config.embedder
        self.reranker = config.reranker
        self.retrievers = {}
        self._search_lock = threading.Lock()

    def build_from_database(self) -> None:
        """Подготовить поиск по сохранённому корпусу PostgreSQL."""
        from database.connection import SessionLocal
        from database.repository import ChunkRepository
        from rag.index.pgvector_dense import PgvectorRetriever

        with SessionLocal() as session:
            chunks = [
                Chunk(doc_id=row.doc_id, chunk_id=str(row.id), text=row.text, metadata=row.metadata_)
                for row in ChunkRepository(session).get_chunks(include_embeddings=False)
            ]
        if not chunks:
            raise ValueError("Таблица chunks пуста: сначала загрузите чанки в PostgreSQL")

        print(f"[rag] Источник: pgvector, чанков: {len(chunks)}", flush=True)
        self.retrievers = build_retrievers(
            chunks,
            self.config,
            dense_retriever=PgvectorRetriever(self.embedder, SessionLocal),
        )
        print(f"[rag] Поиск готов: {', '.join(self.retrievers)}", flush=True)

    def search_chunks(self, query: str) -> list[RetrievedChunk]:
        with self._search_lock:
            results = self.retrievers[
                self.config.retrieval_type
            ].retrieve(query, k=self.config.top_k)
            if self.config.use_reranker==True:
                results = self.do_rerank(query, results)
            # print(results[0])
            return results

    def format_chunk(self, chunk: RetrievedChunk) -> str:
        return (
            f"Шапка документа:\n{chunk.metadata.get('head_doc', '')}\n\n"
            f"Метаданные:\n{chunk.metadata.get('info', '')}\n\n"
            f"Текст:\n{chunk.text}"
        )

    def do_rerank(
        self, query: str, top_result: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        # print(top_result[0])
        texts = [self.format_chunk(chunk) for chunk in top_result]

        # Реранкер возвращает (индекс, score)
        rankings = self.reranker.rerank(query, texts)

        # Возвращаем исходные RetrievedChunk в новом порядке
        return [top_result[index] for index in rankings]


def main():
    rag = RAG(RAGConfig())
    rag.build_from_database()
    results = rag.search_chunks("Какова ответственность сторон?")
    for chunk in results:
        print(chunk.doc_id, chunk.text)


if __name__ == "__main__":
    main()
