# Ассистент

Чат по внутренней базе знаний. Вопрос идёт в FastAPI, ответ возвращается потоком SSE. Поиск гибридный: BM25 по тексту + pgvector по сохранённым векторам, затем реранкер. Генерация ответа — через удалённый LLM. Локальных моделей и GPU нет.

## Запуск

Нужны Docker и Compose v2. Заполните `.env` рядом с `docker-compose.yml`:

- `POSTGRES_PASSWORD` — обязателен;
- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` — чат-модель;
- `EMB_MODEL`, `RERANKER_MODEL` — модели эмбеддингов и реранкера;
- ключи для них задаются отдельно (`EMBEDDER_API_KEY`, `RERANKER_API_KEY`), иначе берётся `LLM_API_KEY`.

```bash
docker compose up -d --build
docker compose logs -f backend
```

- чат: http://localhost:8080
- API: http://localhost:8000/api/health
- документация: http://localhost:8000/docs

Проверка готовности:

```bash
curl http://localhost:8000/api/health
# {"status":"ok","agent":true}
```

Пока индекс строится, `/api/chat` ждёт готовности до 240 с, а nginx отдаёт JSON с `Retry-After` вместо HTML-ошибки.

## База знаний

При старте `python -m database.bootstrap` (вызывается из `backend/docker-entrypoint.sh`):

1. создаёт расширение `vector` и таблицу `chunks`;
2. если таблица пуста — читает `dataset/merged.csv` и загружает чанки через embedding API одной транзакцией;
3. если чанки уже есть — импорт пропускается;
4. если размерность сохранённых векторов не совпадает с `EMBEDDING_DIM` — таблица удаляется и создаётся заново.

Одновременные старты сериализуются блокировкой PostgreSQL. Старт с заполненной БД занимает несколько секунд и не делает вызовов embedding API.

Размерность задаётся в `database/create_tables.py` (`EMBEDDING_DIM = 4096`, модель `Qwen/Qwen3-Embedding-8B`). Смена модели требует изменения обоих значений: `EMB_MODEL` и `EMBEDDING_DIM`. У провайдера доступны `Qwen/Qwen3-Embedding-0.6B` (1024), `4B` (2560), `8B` (4096), `RERANKER_MODEL=Qwen/Qwen3-Reranker-8B`.

Чтобы применить изменения CSV к заполненной таблице, очистите `chunks` и перезапустите backend — bootstrap импортирует корпус заново. Это платные вызовы embedding API (сейчас 542 чанка, батчами по 32).

Формат CSV: обязательные колонки `chunk`, `metadata`, `title`; необязательная `head` попадает в `metadata.head_doc`. Том `postgres_data` переживает `docker compose down`; `docker compose down -v` удаляет данные.

## Устройство

```
frontend/   React + Vite, nginx; проксирует /api на backend без буферизации SSE
backend/    FastAPI: /api/chat, история диалогов в памяти процесса, SSE, warm_up()
agents/     LangGraph-агент, разбор реплик диалога, вызовы LLM
rag/        RAGConfig, RAG: BM25, pgvector, hybrid, реранкер;
            provider_api.py — вызовы embeddings/rerank API
database/   подключение, схема, импорт CSV, bootstrap
script/     no_llm_solution.py, local_solution.py, txt_to_csv.py, rag_review.py
dataset/    merged.csv (542 чанка), questions.csv, result_chunks.csv
to_resolve/question/  JSON с ответами, которые агент не смог дать
```

История живёт в памяти одного процесса: при рестарте теряется, несколько воркеров uvicorn не поддерживаются. Лимиты — 8 реплик и 6000 символов.

Отказы (`status == "refused"`) сохраняются в `to_resolve/question/`: `answer` и последние 10 реплик.

## Скрипты

Запуск из корня репозитория. Для локального запуска нужен PostgreSQL с pgvector; переменные БД должны быть выставлены до старта процесса. Compose подставляет `POSTGRES_HOST=postgres`, локально используйте `127.0.0.1`, `POSTGRES_USER=rag`, `POSTGRES_DB=legal_assistant`.

```bash
python script/no_llm_solution.py   # только поиск: чанки в submission.csv, без LLM
python script/local_solution.py    # поиск + агент с LLM, ответы в submission.csv
python script/txt_to_csv.py file.txt [out.csv]        # чанкование TXT
python script/txt_to_csv.py folder/ [out/] [--merge]   # пакетно
```

Оба solution-скрипта строят индекс из PostgreSQL через `rag.build_from_database()`, а не из CSV.

## API

| Метод | Путь | Назначение |
| --- | --- | --- |
| `GET` | `/` | описание сервиса |
| `GET` | `/api/health` | `{"status":"ok","agent":true}` |
| `POST` | `/api/chat` | SSE: `meta` → `token*` → `done` |
| `GET` | `/api/conversations/{id}` | история диалога |
| `DELETE` | `/api/conversations/{id}` | удалить диалог |
| `POST` | `/api/conversations/{id}/close` | вкладка закрылась |

```bash
curl -N http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"Какая арендная плата по договору аренды?","conversation_id":"tab-1"}'
```

Подробности про SSE и жизненный цикл диалога — `backend/README.md`.

## Локальная разработка и тесты

```bash
pip install -r backend/requirements.txt
python -m database.bootstrap
uvicorn backend.main:app --reload --port 8000     # из корня проекта

cd frontend && npm install && npm run dev         # http://localhost:5173

python -m pytest backend/test_main.py -q
python -m unittest database.test_bootstrap -v
```

Тесты backend подменяют агента заглушкой: проверяют SSE, историю и закрытие вкладки. Тест bootstrap требует доступной БД с pgvector.

## Минимум ресурсов

1–2 vCPU, 2 ГБ RAM, 20 ГБ диска; GPU не нужен. Текущий стек потребляет около 300 МБ памяти, образы — около 1,5 ГБ. При сборке образов на сервере закладывайте 30+ ГБ: build-кэш быстро растёт.

Стек: React · TypeScript · FastAPI · LangGraph · PostgreSQL + pgvector · BM25 · SSE · Docker · nginx.
