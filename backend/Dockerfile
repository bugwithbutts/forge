FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend ./backend
COPY rag ./rag
COPY script ./script
COPY agents ./agents
COPY database ./database

# Корпус для первого импорта в PostgreSQL.
COPY dataset/result_chunks.csv ./dataset/result_chunks.csv

WORKDIR /app/backend
EXPOSE 8000

ENTRYPOINT ["/bin/sh", "/app/backend/docker-entrypoint.sh"]

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
