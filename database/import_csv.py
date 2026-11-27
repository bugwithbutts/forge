import argparse
from typing import TYPE_CHECKING

import pandas as pd
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from database.connection import SessionLocal
from database.create_tables import EMBEDDING_DIM, ChunkModel

if TYPE_CHECKING:
    from rag.config import RAGConfig


def load_csv(path: str) -> pd.DataFrame:
    """Загрузка и проверка CSV."""
    df = pd.read_csv(path, keep_default_na=False)

    required_columns = {"chunk", "metadata", "title"}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Отсутствуют столбцы: {missing}")

    df = df[df["chunk"].astype(str).str.strip() != ""].copy()
    df = df.reset_index(drop=True)

    return df

def lock_import(session: Session) -> None:
    """Сериализовать ручной и автоматический импорт до конца транзакции."""
    session.execute(text("SELECT pg_advisory_xact_lock(7348201601)"))


def import_required(session: Session) -> bool:
    count = session.scalar(select(func.count()).select_from(ChunkModel))
    if count:
        print(f"[database] В БД уже есть {count} чанков, импорт пропущен", flush=True)
    return count == 0


def insert_chunks(session: Session, csv_path: str, config: "RAGConfig") -> int:
    """Записать корпус в транзакции, в которой вызывающий держит блокировку."""
    df = load_csv(csv_path)
    print(f"[database] Чанков в CSV: {len(df)}", flush=True)
    batch_size = config.batch_size

    for start in range(0, len(df), batch_size):
        rows = list(df.iloc[start:start + batch_size].itertuples(index=False))
        embeddings = config.embedder.encode_passages([str(row.chunk) for row in rows])
        expected_shape = (len(rows), EMBEDDING_DIM)
        if embeddings.shape != expected_shape:
            raise ValueError(
                f"Неверная размерность эмбеддингов: {embeddings.shape}. "
                f"Ожидается {expected_shape}"
            )

        chunks = []
        for row, embedding in zip(rows, embeddings, strict=True):
            metadata = {"info": str(row.metadata)}
            if hasattr(row, "head"):
                metadata["head_doc"] = str(row.head)
            chunks.append(
                ChunkModel(
                    doc_id=str(row.title),
                    text=str(row.chunk),
                    metadata_=metadata,
                    embedding=embedding.tolist(),
                )
            )
        session.add_all(chunks)
        session.flush()
        print(f"[database] Подготовлено векторов: {start + len(rows)}/{len(df)}", flush=True)

    return len(df)


def import_chunks(csv_path: str, config: "RAGConfig") -> None:
    """Заполнить подготовленную пустую таблицу chunks."""
    with SessionLocal.begin() as session:
        lock_import(session)
        if not import_required(session):
            return
        imported = insert_chunks(session, csv_path, config)
    print(f"[database] Импорт завершён, сохранено чанков: {imported}", flush=True)

if __name__ == "__main__":
    from rag.config import RAGConfig

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        required=True,
        help="Путь к CSV с чанками",
    )

    args = parser.parse_args()

    config = RAGConfig()

    import_chunks(
        csv_path=args.csv,
        config=config,
    )
