# Backend — FastAPI-сервис чат-бота «Ассистент»

Сервис принимает новый вопрос и `conversation_id`, хранит историю диалога в
памяти процесса и отдаёт ответ агента потоком SSE.

История живёт в памяти процесса: при рестарте контейнера диалоги теряются.
Несколько воркеров uvicorn тоже не подходят — у каждого процесса свой словарь.

## Файлы

- `main.py` — приложение, эндпоинты, память диалогов, SSE;
- `test_main.py` — pytest-тесты потока и памяти;
- `requirements.txt` / `requirements-dev.txt` — зависимости.

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
python -m database.bootstrap
uvicorn backend.main:app --reload --port 8000
```

Команды запускаются из корня проекта. Перед запуском экспортируйте настройки
PostgreSQL с pgvector и переменные API из [`.env.example`](../.env.example).
Bootstrap заполняет пустую таблицу `chunks` из `RAGConfig.chunks_csv_path`.
Эмбеддинги, реранкинг и генерация используют внешние API.

Документация — http://127.0.0.1:8000/docs.

## API

| Метод | Путь | Назначение |
| --- | --- | --- |
| `GET` | `/` | описание сервиса |
| `GET` | `/api/health` | `{"status":"ok","agent":true}` |
| `GET` | `/api/turnstile/status` | состояние проверки и публичный ключ виджета |
| `POST` | `/api/turnstile/verify` | проверка токена Cloudflare и выдача сессии |
| `POST` | `/api/chat` | поток SSE: `meta` → `token*` → `done` |
| `GET` | `/api/conversations/{id}` | история диалога |
| `DELETE` | `/api/conversations/{id}` | сброс диалога |
| `POST` | `/api/conversations/{id}/close` | сигнал «вкладка закрылась» |

При включённом Turnstile маршруты чата и диалогов требуют действительную сессию.
Без неё API возвращает `401`.

### `POST /api/chat`

```json
{ "query": "А до какого числа её вносить?", "conversation_id": "9f1c…" }
```

`conversation_id` необязателен: если его нет, сервер сгенерирует свой и вернёт
в первом событии. Допустимы латиница, цифры и дефис, 8–64 символа.

Ответ — `text/event-stream`:

```
data: {"type": "meta", "conversationId": "9f1c…"}
data: {"type": "token", "text": "Арендная плата "}
data: {"type": "done", "answer": "…", "latencyMs": 4210}
data: [DONE]
```

При ошибке агента вместо `token*` приходит `{"type": "error", "message": "…"}`.

### Как собирается запрос к агенту

История хранится как список реплик `{"role", "content"}`. Перед вызовом она
обрезается (не больше 8 реплик и 6000 символов) и склеивается в строку с
метками `Пользователь:` / `Ассистент:`. Двоеточия в метках ролей внутри
пользовательского текста заменяются на `∶`, чтобы нельзя было подделать
реплику ассистента.

### Жизненный цикл диалога

- `conversation_id` генерирует фронтенд и хранит в `sessionStorage`: у каждой
  вкладки свой диалог, который переживает F5;
- при закрытии вкладки браузер шлёт beacon на `/close`; сервер помечает диалог
  и удаляет его через 15 секунд;
- если страница перезагрузилась, следующий запрос с тем же id отменяет
  удаление. Beacon, пришедший после запроса новой страницы, отбрасывается по
  метке времени (`{"status":"stale"}`);
- диалог без запросов удаляется через 30 минут.

## Тесты

```bash
pip install -r backend/requirements-dev.txt
python -m pytest -q backend
```

Тесты используют агента-заглушку. В тестах Turnstile также подменяются Cloudflare и хранилище сессий.

## Docker

Для защиты чата создайте виджет Cloudflare Turnstile для домена сайта и укажите
ключи `TURNSTILE_SITE_KEY`, `TURNSTILE_SECRET_KEY` и `TURNSTILE_ENABLED=true` в
`.env`. Бэкенд хранит двухчасовые сессии в отдельной таблице PostgreSQL и
передаёт браузеру публичный ключ виджета.

Чтобы отключить проверку, задайте `TURNSTILE_ENABLED=false` и примените
конфигурацию командой `docker compose up -d backend`. Фронтенд читает настройку
при открытии сайта.

Из корня репозитория:

```bash
docker compose up --build
```

Образ бэкенда включает папку `dataset/`. При запуске контейнера
`docker-entrypoint.sh` выполняет импорт в PostgreSQL перед стартом Uvicorn.
Compose читает настройки API и Turnstile из корневого `.env`.

Backend всегда выполняет векторный поиск в PostgreSQL через pgvector. Состояние импорта
и подготовки поиска видно в `docker compose logs -f backend`, а готовность
показывает `/api/health`.
