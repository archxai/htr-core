# htr-core-main/cyrillic-recognition/Dockerfile
# CPU-only ONNX Runtime service for Cyrillic recognition

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONFAULTHANDLER=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_DOWNLOAD_TIMEOUT=300 \
    ONNX_THREADS=4 \
    EXECUTION_PROVIDER=CPUExecutionProvider \
    ARCHXAI_ONNX_MATERIALIZED_DIR=/root/.cache/huggingface/materialized_onnx

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Hugging Face and ONNX caches
RUN mkdir -p \
    /root/.cache/huggingface \
    /root/.cache/huggingface/materialized_onnx \
    && chmod -R 777 /root/.cache/huggingface

# Install dependencies first for Docker layer caching
COPY requirements.txt ./

RUN pip install \
    --no-cache-dir \
    --break-system-packages \
    -r requirements.txt

# Application
COPY app.py ./

# Remove installation caches only.
# Do NOT remove Hugging Face model cache.
RUN rm -rf \
    /root/.cache/pip \
    /tmp/pip-* \
    && find /usr/local \
       -name "*.pyc" \
       -delete \
    && find /usr/local \
       -name "__pycache__" \
       -type d \
       -exec rm -rf {} + \
       2>/dev/null || true

EXPOSE 8091

HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --retries=10 \
    --start-period=300s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8091/health', timeout=5)" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8091", "--workers", "1"]