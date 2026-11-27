from __future__ import annotations

import csv
import io
import math
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from xml.etree import ElementTree as ET
import httpx

def env(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    return default if not value or value == name else value


def env_int(name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(env(name))))
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    try:
        return max(0.0, min(2.0, float(env(name))))
    except ValueError:
        return default
    
def required_env(*names: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()

    raise ValueError(
        f"Required environment variable is missing or empty: {' or '.join(names)}"
    )

API_BASE = required_env(
    "LLM_BASE_URL", "BASE_URL", "OPENAI_BASE_URL"
).rstrip("/")

LLM_KEY = required_env("LLM_API_KEY", "OPENAI_API_KEY")
RERANK_KEY = os.getenv("RERANKER_API_KEY") or LLM_KEY
EMBED_KEY = os.getenv("EMBEDDER_API_KEY") or LLM_KEY

LLM_MODEL = required_env("LLM_MODEL")
EMB_MODEL = required_env("EMB_MODEL")
RERANKER_MODEL = required_env("RERANKER_MODEL")

TOP_K = env_int("TOP_K", 4, 1, 8)
RERANKER_TOP_N = env_int("RERANKER_TOP_N", 2, 1, 5)
MAX_TOKENS = env_int("MAX_TOKENS", 1024, 128, 8192)
MAX_WORKERS = env_int("MAX_WORKERS", 2, 1, 8)
TEMPERATURE = env_float("TEMPERATURE", 0.0)

CHUNKER = os.getenv("CHUNKER") or "common"
SNIPPET_CHARS = 1200
FALLBACK = "Не удалось получить ответ."
WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]{4,}")

def post(client: httpx.Client, path: str, key: str, payload: dict) -> dict:
    if not key:
        raise ValueError("На платформе отсутствует API-ключ")
    response = client.post(
        API_BASE + path,
        headers={"Authorization": "Bearer " + key},
        json=payload,
    )
    response.raise_for_status()
    return response.json()

def embeddings(client: httpx.Client, texts: list[str]) -> list[list[float]]:
    """Пример вызова EMB_MODEL через POST /embeddings."""
    result = post(client, "/embeddings", EMBED_KEY, {
        "model": EMB_MODEL,
        "input": texts,
        "encoding_format": "float",
    })
    vectors: list[list[float] | None] = [None] * len(texts)
    for position, item in enumerate(result["data"]):
        index = int(item.get("index", position))
        if index < 0 or index >= len(texts):
            raise ValueError("Некорректный индекс embedding")
        vector = item["embedding"]
        norm = math.sqrt(sum(float(x) ** 2 for x in vector)) or 1.0
        vectors[index] = [float(x) / norm for x in vector]
    if any(v is None for v in vectors):
        raise ValueError("Получены не все embeddings")
    return vectors  # type: ignore[return-value]

def rerank(client: httpx.Client, question: str, docs: list[str], top_k: int) -> list[int]:
    """Пример вызова RERANKER_MODEL через POST /rerank."""
    result = post(client, "/rerank", RERANK_KEY, {
        "model": RERANKER_MODEL,
        "query": question,
        "documents": [chunk for chunk in docs],
        "top_n": min(top_k, len(docs)),
    })
    items = result.get("results", result.get("data", []))
    indices = [int(item["index"]) for item in items]
    return [i for i in indices if 0 <= i < len(docs)][:top_k]