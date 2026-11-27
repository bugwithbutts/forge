# Frontend — чат-бот «Ассистент»

Браузерный чат на React + TypeScript + Vite. Ответы приходят потоком SSE от
FastAPI-бэкенда из `../backend`.

```bash
cd frontend
npm install
npm run dev
```

Откройте http://localhost:5173. Vite проксирует `/api` на порт 8000.
Инструкция по запуску FastAPI есть в [backend/README.md](../backend/README.md).

Если на бэкенде включён Turnstile, при открытии сайта браузер сначала
проверяет сессию и при необходимости показывает виджет. Настройка приходит
из API, поэтому переключение Turnstile не требует пересборки фронтенда.

Файлы:

- `src/TurnstileGate.tsx` — проверка доступа перед открытием чата;
- `src/App.tsx` — весь интерфейс и состояние чата;
- `src/api.ts` — SSE-поток, история диалога и `conversation_id` вкладки;
- `src/styles.css` — оформление.

В Docker фронтенд собирается в `frontend/Dockerfile` и раздаётся nginx
(`nginx.conf`): `/api/` проксируется на контейнер `backend`, буферизация SSE
отключена.
