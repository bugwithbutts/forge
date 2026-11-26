# Веса собираются независимо от зависимостей приложения.
FROM python:3.11-slim AS embedding-model

RUN pip install --no-cache-dir huggingface-hub
RUN HF_HUB_DISABLE_PROGRESS_BARS=1 \
    python -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small', local_dir='/opt/models/multilingual-e5-small', ignore_patterns=['*.bin', '*.onnx', '*.h5', '*.msgpack', 'onnx/*', 'openvino/*', '.cache/*'])"

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

# Запасная копия для запуска без модели в ./models.
COPY --from=embedding-model /opt/models /opt/models

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend ./backend
COPY rag ./rag
COPY script ./script
COPY agents ./agents
COPY database ./database

# Корпус для первого импорта в PostgreSQL.
COPY dataset/result_chunks.csv ./dataset/result_chunks.csv

# Модель с хоста не копируется через build context (это 2 ГБ): compose
# монтирует ./models в /app/models, а запасная копия уже лежит в /opt/models.
WORKDIR /app/backend
EXPOSE 8000

ENTRYPOINT ["/bin/sh", "/app/backend/docker-entrypoint.sh"]

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
