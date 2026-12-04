FROM python:3.11-slim-bookworm AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libpq-dev \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu \
    && /opt/venv/bin/pip install -r requirements.txt \
    && /opt/venv/bin/pip check

FROM python:3.11-slim-bookworm AS runtime
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/data XDG_CACHE_HOME=/data/models HF_HOME=/data/models/huggingface \
    TORCH_HOME=/data/models/torch UPLOAD_DIR=/data/uploads
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 libpq5 tesseract-ocr \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 auditor \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /data auditor \
    && mkdir -p /data/uploads /data/models /app \
    && chown -R 10001:10001 /data
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY app/ ./app/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=4)" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
