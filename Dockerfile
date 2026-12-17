FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libxml2-dev \
    libxslt1-dev \
    curl \
    fonts-dejavu-core \
    tesseract-ocr \
    tesseract-ocr-mon \
    tesseract-ocr-rus \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Optionally install local BAAI/bge-m3 weights if INSTALL_LOCAL_EMBEDDINGS=true
ARG INSTALL_LOCAL_EMBEDDINGS=false
COPY requirements-local-embeddings.txt .
RUN if [ "$INSTALL_LOCAL_EMBEDDINGS" = "true" ]; then pip install -r requirements-local-embeddings.txt; fi

RUN groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --create-home appuser \
    && mkdir -p /app/data

COPY --chown=appuser:appgroup . .
RUN chown -R appuser:appgroup /app/data

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/health || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
