# API image for Cloud Run. Stateless: vectors and chunk text live in hosted Qdrant
# (ES_TEXT_STORE=qdrant); secrets arrive at runtime from Secret Manager, never in the image.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/models \
    ES_TEXT_STORE=qdrant \
    ES_DATA_DIR=/tmp/es/data \
    ES_CACHE_DIR=/tmp/es/cache \
    ES_RESULTS_DIR=/tmp/es/results \
    ES_API_KEYS_FILE=/secrets/api_keys.json

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install . \
    # Bake the BM25 query model into the image so cold starts don't download it.
    && python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding('Qdrant/bm25')" \
    && useradd --create-home --uid 10001 app && chown -R app /app

USER app
EXPOSE 8080
# Cloud Run sets PORT. One worker: endpoints are sync and run in its thread pool.
CMD ["sh", "-c", "exec uvicorn es.api.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
