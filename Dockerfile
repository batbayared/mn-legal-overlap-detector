FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    libxml2-dev \
    libxslt1-dev \
    curl \
    fonts-dejavu-core \
    tesseract-ocr \
    tesseract-ocr-mon \
    tesseract-ocr-rus \
    && rm -rf /var/lib/apt/lists/*

ARG TARGETARCH
RUN set -eu; \
    case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
      arm64|aarch64) \
        OA_ARCHIVE="ontology-anything-v0.1.0-aarch64-unknown-linux-gnu.tar.gz"; \
        OA_SHA256="7356bc01f3a054b500097bd7970ff7db6b11689c687d957a99f7c6cc359605e8" ;; \
      amd64|x86_64) \
        OA_ARCHIVE="ontology-anything-v0.1.0-x86_64-unknown-linux-gnu.tar.gz"; \
        OA_SHA256="7daccc1b2a466e73023b76978c584f3bbfd401267f955da53988951c4ff6a72f" ;; \
      *) echo "Unsupported architecture: ${TARGETARCH:-unknown}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "https://github.com/gogoymh/ontology-anything/releases/download/v0.1.0/${OA_ARCHIVE}" -o /tmp/oa.tar.gz; \
    echo "${OA_SHA256}  /tmp/oa.tar.gz" | sha256sum -c -; \
    mkdir -p /tmp/oa-extract; \
    tar -xzf /tmp/oa.tar.gz -C /tmp/oa-extract; \
    OA_BIN="$(find /tmp/oa-extract -type f -name ontology-anything | head -n 1)"; \
    install -m 0755 "$OA_BIN" /usr/local/bin/ontology-anything; \
    rm -rf /tmp/oa.tar.gz /tmp/oa-extract; \
    ontology-anything --version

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
