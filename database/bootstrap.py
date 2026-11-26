"""Подготовить PostgreSQL и один раз импортировать исходный корпус."""

from pathlib import Path

import httpx
from sqlalchemy import func, select

from database.connection import SessionLocal
from database.create_tables import EMBEDDING_DIM, ChunkModel, create_schema
from database.import_csv import import_required, insert_chunks, lock_import


def _stored_dim(session) -> int | None:
    """Размерность уже сохранённых векторов (None, если таблица пуста)."""
    statement = select(func.vector_dims(ChunkModel.embedding)).limit(1)
    value = session.scalar(statement)
    return int(value) if value is not None else None


def main():
    print("[database] Проверяем схему и наличие чанков в PostgreSQL", flush=True)
    with SessionLocal.begin() as session:
        lock_import(session)
        create_schema(session.connection())

        stored_dim = _stored_dim(session)
        if stored_dim is not None and stored_dim != EMBEDDING_DIM:
            print(
                f"[database] Старая размерность {stored_dim} != {EMBEDDING_DIM}, "
                "пересоздаём таблицу",
                flush=True,
            )
            ChunkModel.__table__.drop(bind=session.connection(), checkfirst=True)
            create_schema(session.connection())

        if not import_required(session):
            return

        from rag.config import RAGConfig

        repo_root = Path(__file__).resolve().parents[1]
        with httpx.Client(timeout=120) as client:
            config = RAGConfig(client=client, use_reranker=False)
            print("[database] БД пуста, импорт CSV через embedding API", flush=True)
            imported = insert_chunks(
                session,
                str(repo_root / "dataset" / "result_chunks.csv"),
                config,
            )
        if not imported:
            raise RuntimeError("После импорта таблица chunks осталась пустой")
    print(f"[database] Импорт завершён, сохранено чанков: {imported}", flush=True)


if __name__ == "__main__":
    main()
