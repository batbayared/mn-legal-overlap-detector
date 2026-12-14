FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libxml2-dev \
    libxslt1-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Optionally install local BAAI/bge-m3 weights if INSTALL_LOCAL_EMBEDDINGS=true
ARG INSTALL_LOCAL_EMBEDDINGS=false
COPY requirements-local-embeddings.txt .
RUN if [ "$INSTALL_LOCAL_EMBEDDINGS" = "true" ]; then pip install -r requirements-local-embeddings.txt; fi

COPY . .

EXPOSE 8080

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
