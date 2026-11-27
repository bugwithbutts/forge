# Ассистент

Чат по внутренней базе знаний. Вопрос идёт в FastAPI, ответ возвращается потоком SSE. BM25 и pgvector находят чанки, внешний реранкер упорядочивает их через `POST /rerank`, а агент передаёт контекст удалённой LLM.

## Запуск

Нужны Docker и Compose v2. Создайте `.env` рядом с `docker-compose.yml` по [шаблону](.env.example) и задайте параметры:

- `POSTGRES_PASSWORD` — обязателен;
- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` — чат-модель;
- `EMB_MODEL`, `RERANKER_MODEL` — модели эмбеддингов и реранкера;
- `TURNSTILE_ENABLED=true` и ключи `TURNSTILE_SITE_KEY`, `TURNSTILE_SECRET_KEY` включают проверку Cloudflare перед доступом к чату. Для отключения задайте `TURNSTILE_ENABLED=false`.

```bash
docker compose up -d --build
docker compose logs -f backend
```

- чат: http://localhost:8080
- готовность API: http://localhost:8080/api/health

Проверка готовности:

```bash
curl http://localhost:8080/api/health
# {"status":"ok","agent":true}
```

Пока индекс строится, `/api/chat` ждёт готовности до 240 с, а nginx отдаёт JSON с `Retry-After` вместо HTML-ошибки.

При включённом Turnstile backend проверяет токен через Siteverify и выдаёт сессию на 2 часа. Для переключения проверки после изменения `.env` выполните `docker compose up -d backend`. Фронтенд получает настройку при открытии страницы. Подробности в [README бэкенда](backend/README.md).

## База знаний

При старте `python -m database.bootstrap` (вызывается из `backend/docker-entrypoint.sh`):

1. создаёт расширение `vector` и таблицу `chunks`;
2. если таблица пуста — читает CSV из `RAGConfig.chunks_csv_path` (по умолчанию `dataset/merged.csv`), вычисляет эмбеддинги через API и сохраняет чанки одной транзакцией;
3. если чанки уже есть — импорт пропускается;
4. если размерность сохранённых векторов не совпадает с `EMBEDDING_DIM` — таблица удаляется и создаётся заново.

Одновременные старты сериализуются блокировкой PostgreSQL. При старте с заполненной БД эмбеддинги корпуса берутся из PostgreSQL. При поиске API вычисляет эмбеддинг вопроса.

При смене модели эмбеддингов проверьте, что `EMB_MODEL` и `EMBEDDING_DIM` в `database/create_tables.py` соответствуют друг другу. Для `Qwen/Qwen3-Embedding-8B` размерность равна 4096. Чтобы загрузить обновлённый CSV с той же размерностью, понадобится очистить таблицу `chunks` и повторить импорт. Импорт вызывает платный API эмбеддингов.

Формат CSV: обязательные колонки `chunk`, `metadata`, `title`; необязательная `head` попадает в `metadata.head_doc`. Том `postgres_data` переживает `docker compose down`; `docker compose down -v` удаляет данные.

## Устройство

```
frontend/   React + Vite, nginx; проксирует /api на backend без буферизации SSE
backend/    FastAPI: /api/chat, история диалогов в памяти процесса, SSE, warm_up()
agents/     LangGraph-агент, разбор реплик диалога, вызовы LLM
rag/        RAGConfig, RAG: BM25, pgvector, hybrid, реранкер;
            provider_api.py — вызовы embeddings/rerank API
database/   подключение, схема, импорт CSV, bootstrap
script/     подготовка CSV, расшифровка сокращений, пакетный поиск
dataset/    merged.csv, glossary.csv, extended.csv, questions.csv
to_resolve/question/  JSON с ответами, которые агент не смог дать
```

История живёт в памяти одного процесса: при рестарте теряется, несколько воркеров uvicorn не поддерживаются. Лимиты — 8 реплик и 6000 символов.

Отказы (`status == "refused"`) сохраняются в `to_resolve/question/`: `answer` и последние 10 реплик.

## Документация по модулям

- [Backend](backend/README.md) — FastAPI, SSE и Turnstile.
- [Frontend](frontend/README.md) — локальный запуск интерфейса.
- [RAG](rag/README.md) — импорт корпуса, поиск и реранкинг.
- [Скрипты](script/README.md) — подготовка чанков и пакетный запуск.
- [Агенты](agents/README.md) — граф обработки запроса.

## API

| Метод | Путь | Назначение |
| --- | --- | --- |
| `GET` | `/` | описание сервиса |
| `GET` | `/api/health` | `{"status":"ok","agent":true}` |
| `GET` | `/api/turnstile/status` | состояние проверки и публичный ключ |
| `POST` | `/api/turnstile/verify` | проверка токена и выдача сессии |
| `POST` | `/api/chat` | SSE: `meta` → `token*` → `done` |
| `GET` | `/api/conversations/{id}` | история диалога |
| `DELETE` | `/api/conversations/{id}` | удалить диалог |
| `POST` | `/api/conversations/{id}/close` | вкладка закрылась |

Следующий пример рассчитан на запуск с отключённым Turnstile. При включённой проверке запросы к чату и диалогам требуют сессионную cookie.

```bash
curl -N http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"Какая арендная плата по договору аренды?","conversation_id":"tab-test-123"}'
```

Подробности про SSE и жизненный цикл диалога — `backend/README.md`.

## Локальная разработка и тесты

Для запуска вне Docker подготовьте PostgreSQL с pgvector и экспортируйте настройки подключения и API из `.env`. В отдельных терминалах из корня проекта запустите бэкенд и фронтенд:

```bash
python -m pip install -r backend/requirements.txt
python -m database.bootstrap
uvicorn backend.main:app --reload --port 8000
```

```bash
cd frontend
npm install
npm run dev
```

Vite открывает чат на http://localhost:5173. Документация локального FastAPI доступна на http://localhost:8000/docs.

Тесты из корня проекта:

```bash
python -m pip install -r backend/requirements-dev.txt
python -m pytest -q backend
python -m unittest database.test_bootstrap -v
```

Тесты бэкенда проверяют SSE, историю и Turnstile с заглушками. Тесты bootstrap требуют доступного PostgreSQL с pgvector и создают отдельную тестовую схему.
