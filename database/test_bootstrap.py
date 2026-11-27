"""Интеграционные проверки PostgreSQL в отдельной временной схеме.

Запуск: python -m unittest database.test_bootstrap -v
Используется DATABASE_URL; существующая таблица chunks не затрагивается.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import pandas as pd
from sqlalchemy import func, inspect, select
from sqlalchemy.orm import sessionmaker

from database import bootstrap
from database.connection import engine
from database.create_tables import EMBEDDING_DIM, ChunkModel
from rag.config import RAGConfig
from rag.index.pgvector_dense import PgvectorRetriever
from rag.rag_pipeline import RAG


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        schema = "test_bootstrap_" + uuid4().hex
        self.schema = schema
        with engine.begin() as connection:
            connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
        self.addCleanup(self.drop_schema, schema)
        self.test_engine = engine.execution_options(schema_translate_map={None: schema})
        self.sessions = sessionmaker(bind=self.test_engine, expire_on_commit=False)
        for module in ("database.bootstrap", "database.connection", "database.import_csv"):
            patcher = patch(f"{module}.SessionLocal", self.sessions)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.frame = pd.DataFrame([
            {"title": "doc", "chunk": f"text {i}", "metadata": "info"}
            for i in range(3)
        ])
        self.embedder = Mock()
        self.embedder.encode_passages.side_effect = lambda texts: np.full((len(texts), EMBEDDING_DIM), 0.1)
        self.config = SimpleNamespace(
            embedder=self.embedder, batch_size=2, chunks_csv_path="dataset/custom.csv",
        )

    def drop_schema(self, schema):
        with engine.begin() as connection:
            connection.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')

    def count(self):
        with self.sessions() as session:
            return session.scalar(select(func.count()).select_from(ChunkModel))

    def run_bootstrap(self):
        with (
            patch("rag.config.RAGConfig", return_value=self.config),
            patch("database.import_csv.load_csv", return_value=self.frame),
        ):
            bootstrap.main()

    def test_first_start_imports_and_second_start_skips(self):
        self.run_bootstrap()
        self.assertEqual(self.count(), 3)
        self.embedder.encode_passages.reset_mock()
        with patch("database.bootstrap.insert_chunks") as importer:
            bootstrap.main()
        importer.assert_not_called()
        self.embedder.encode_passages.assert_not_called()
        self.assertEqual(self.count(), 3)

    def test_hybrid_search_uses_postgres_vectors_and_encodes_only_queries(self):
        self.run_bootstrap()
        rag = RAG(RAGConfig(use_reranker=False))
        self.embedder.encode_passages.reset_mock()
        self.embedder.encode_queries.return_value = np.full((1, EMBEDDING_DIM), 0.1)
        rag.embedder = self.embedder

        rag.build_from_database()
        hits = rag.search_chunks("text 1")

        self.assertIsInstance(rag.retrievers["dense"], PgvectorRetriever)
        self.embedder.encode_passages.assert_not_called()
        self.embedder.encode_queries.assert_called_once_with(["text 1"])
        self.assertIn("text 1", [hit.text for hit in hits])
        self.assertEqual(len(hits), 3)

    def test_manual_import_skips_populated_table_before_reading_csv(self):
        from database.import_csv import import_chunks

        self.run_bootstrap()
        self.embedder.encode_passages.reset_mock()
        import_chunks("does-not-exist.csv", self.config)
        self.embedder.encode_passages.assert_not_called()
        self.assertEqual(self.count(), 3)

    def test_failed_import_rolls_back_and_retry_succeeds(self):
        self.embedder.encode_passages.side_effect = [
            np.full((2, EMBEDDING_DIM), 0.1), RuntimeError("embedding failed"),
        ]
        with self.assertRaisesRegex(RuntimeError, "embedding failed"):
            self.run_bootstrap()
        self.assertFalse(inspect(engine).has_table("chunks", schema=self.schema))
        self.embedder.encode_passages.side_effect = lambda texts: np.full((len(texts), EMBEDDING_DIM), 0.1)
        self.run_bootstrap()
        self.assertEqual(self.count(), 3)

    def test_empty_csv_does_not_allow_startup(self):
        self.frame = self.frame.iloc[:0]
        with self.assertRaisesRegex(RuntimeError, "осталась пустой"):
            self.run_bootstrap()


if __name__ == "__main__":
    unittest.main()
