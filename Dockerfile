FROM node:lts-slim AS frontend-build

WORKDIR /build
COPY frontend/ ./frontend/
WORKDIR /build/frontend
RUN npm ci && npm run build

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EMBEDDING_CACHE_PATH=/tmp/scope-cache/embeddings.sqlite3

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /tmp/scope-cache \
    && chown -R appuser:appuser /tmp/scope-cache

COPY app/ ./app/
COPY docs/ ./docs/
COPY --from=frontend-build /build/frontend/dist/ ./frontend/dist/

USER appuser

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]
