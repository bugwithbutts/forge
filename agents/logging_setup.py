"""Локальная настройка логирования агентского слоя.

Логи пишутся одновременно в консоль и в файл: один файл на запуск, время
запуска фиксируется в имени файла и в первой строке лога. Файл по умолчанию
``logs/llm_<дата_время>.log`` в корне репозитория.

Настраивается только логгер ``agents``, поэтому в файл не попадают логи
сторонних библиотек. Записываются метаданные вызовов, без текста промптов
и ответов. В каждой строке есть ``question_id``: его привязывает
``question_context`` на время обработки вопроса.

Где включается
--------------
``setup_logging`` вызывается из ``agents.bootstrap.build_local_service`` и
из ``script/prompt_injection_probe.py``. Backend его не вызывает. Файл можно
выключить переменной окружения ``LLM_LOG_FILE=off`` (останется консоль).
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

__all__ = ["question_context", "setup_logging"]

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LOGGER_NAME = "agents"
_OFF_VALUES = {"off", "0", "false", "no"}
_QUESTION_ID: ContextVar[str] = ContextVar("question_id", default="-")


class _QuestionIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.question_id = _QUESTION_ID.get()
        return True


@contextmanager
def question_context(question_id: str | None = None) -> Iterator[str]:
    """Привязать id вопроса ко всем строкам лога внутри контекста."""
    qid = (question_id or "").strip() or uuid.uuid4().hex[:8]
    token = _QUESTION_ID.set(qid)
    try:
        yield qid
    finally:
        _QUESTION_ID.reset(token)


def _resolve_log_file() -> Path | None:
    """Определить путь файла логов по переменной ``LLM_LOG_FILE``.

    Возможные значения:
    - не задана/пустая — новый файл ``logs/llm_<время запуска>.log``;
    - ``off``/``0``/``false``/``no`` — файл отключён;
    - путь — логировать в указанный файл.
    """
    raw = (os.getenv("LLM_LOG_FILE") or "").strip()
    if raw.lower() in _OFF_VALUES:
        return None
    if raw:
        return Path(raw)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return _REPO_ROOT / "logs" / f"llm_{stamp}.log"


def setup_logging() -> Path | None:
    """Включить логи агента: консоль + файл на запуск.

    Returns
    -------
    Path | None
        Путь к файлу логов или ``None``, если файл отключён либо
        логирование уже настроено в этом процессе (повторный вызов — no-op).
    """
    logger = logging.getLogger(_LOGGER_NAME)
    if logger.handlers:
        return None

    level_name = (os.getenv("LOG_LEVEL") or "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s question_id=%(question_id)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    question_id_filter = _QuestionIdFilter()

    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    console.addFilter(question_id_filter)
    logger.addHandler(console)

    log_file = _resolve_log_file()
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(question_id_filter)
        logger.addHandler(file_handler)

    logger.setLevel(level)
    logger.propagate = False

    started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info("=== Запуск: %s ===", started_at)
    if log_file is not None:
        logger.info("Логи этого запуска: %s", log_file)
    return log_file
