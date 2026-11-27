import os

from sqlalchemy import URL, create_engine
from sqlalchemy.orm import sessionmaker


# DATABASE_URL позволяет подключаться к отдельной БД при локальном запуске и в тестах.
# Compose передаёт параметры отдельно, чтобы пароль с особыми символами работал без экранирования.
database_url = os.getenv("DATABASE_URL") or URL.create(
    "postgresql+psycopg",
    username=os.getenv("POSTGRES_USER", "rag"),
    password=os.getenv("POSTGRES_PASSWORD"),
    host=os.getenv("POSTGRES_HOST", "localhost"),
    port=int(os.getenv("POSTGRES_PORT", "5432")),
    database=os.getenv("POSTGRES_DB", "legal_assistant"),
)

engine = create_engine(database_url, pool_pre_ping=True, hide_parameters=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
