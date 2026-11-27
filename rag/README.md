# RAG

`RAG` ищет чанки в корпусе PostgreSQL. Агент использует найденные фрагменты как контекст для ответа.

## Запуск

Из корня репозитория установите зависимости в окружении Python 3.12:

```bash
python -m pip install -r backend/requirements.txt
```

Нужен PostgreSQL с расширением pgvector. Перед запуском передайте настройки подключения к PostgreSQL и переменные API из [`.env.example`](../.env.example) в окружение процесса. Для API задайте `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `EMB_MODEL` и `RERANKER_MODEL`. При необходимости задайте отдельные ключи `EMBEDDER_API_KEY` и `RERANKER_API_KEY`.

Первично заполнить таблицу `chunks` и запустить пример поиска можно так:

```bash
python -m database.bootstrap
python -m rag.rag_pipeline
```

Путь к CSV задаётся в `RAGConfig.chunks_csv_path` (по умолчанию `dataset/merged.csv`). Обязательные колонки — `chunk`, `metadata` и `title`. При импорте вычисляются эмбеддинги чанков, реранкер отключён. Для уже заполненной таблицы импорт пропускается.

## Как работает поиск

1. `build_from_database()` загружает тексты из PostgreSQL и строит BM25 в памяти. Для векторного поиска подключает pgvector.
2. `search_chunks(query)` по умолчанию объединяет результаты BM25 и pgvector. pgvector сравнивает эмбеддинг вопроса с сохранёнными векторами чанков.
3. `ExternalReranker` отправляет вопрос и тексты найденных чанков с метаданными в `POST /rerank` внешнего API. Модель из `RERANKER_MODEL` возвращает индексы кандидатов в порядке релевантности. `RAG` возвращает чанки в этом порядке.

```python
from rag.config import RAGConfig
from rag.rag_pipeline import RAG

rag = RAG(RAGConfig())
rag.build_from_database()
for chunk in rag.search_chunks("Какова ответственность сторон?"):
    print(chunk.doc_id, chunk.chunk_id, chunk.text)
```

## Настройки поиска

Если `use_reranker=False`, поиск пропускает вызов `/rerank`.

| Поле `RAGConfig` | По умолчанию | Назначение |
| --- | --- | --- |
| `retrieval_type` | `"hybrid"` | Режим поиска `bm25`, `dense` или `hybrid` |
| `top_k` | `5` | Сколько кандидатов передать на реранкинг |
| `use_reranker` | `True` | При `False` сохраняется порядок результатов поиска |
| `n_reranks` | `5` | Сколько результатов запросить у реранкера, в пределах числа кандидатов |
| `use_dense` / `use_hybrid` | `True` / `True` | Включают векторный и гибридный поиск |
| `hybrid_w_bm25` / `hybrid_w_dense` | `0.5` / `0.5` | Веса BM25 и векторного поиска |

В режиме `hybrid_score_mode="score"` гибридный поиск складывает взвешенные оценки BM25 и косинусной близости. BM25 нормализуется как `max(score, 0) / (max(score, 0) + hybrid_bm25_scale)`, где масштаб по умолчанию равен `8.0`. Режим `"rank"` использует позиции в выдаче.

## Подготовка чанков

`Chunker` можно использовать отдельно для очистки и разбиения исходных документов. По умолчанию `chunk_size=600`, `chunk_overlap=20`. Для подготовки CSV из TXT см. [инструкции к скриптам](../script/README.md).
