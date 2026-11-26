"""Подготовить PostgreSQL и один раз импортировать исходный корпус."""

from pathlib import Path

from database.connection import SessionLocal
from database.create_tables import create_schema
from database.import_csv import import_required, insert_chunks, lock_import


def main():
    print("[database] Проверяем схему и наличие чанков в PostgreSQL", flush=True)
    with SessionLocal.begin() as session:
        lock_import(session)
        create_schema(session.connection())
        if not import_required(session):
            return

        from rag.config import RAGConfig

        repo_root = Path(__file__).resolve().parents[1]
        model_path = repo_root / "models" / "multilingual-e5-small"
        if not (model_path / "config.json").is_file():
            model_path = Path("/opt/models/multilingual-e5-small")
        config = RAGConfig(embedding_model=str(model_path), use_reranker=False)
        print(f"[database] БД пуста, начинаем импорт CSV. Модель: {model_path}", flush=True)
        imported = insert_chunks(session, str(repo_root / "dataset" / "result_chunks.csv"), config)
        if not imported:
            raise RuntimeError("После импорта таблица chunks осталась пустой")
    print(f"[database] Импорт завершён, сохранено чанков: {imported}", flush=True)


if __name__ == "__main__":
    main()
