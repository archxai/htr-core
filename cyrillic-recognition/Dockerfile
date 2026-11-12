FROM pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime
#FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    HF_HOME=/root/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./

RUN python -m pip install \
    --no-cache-dir \
    --break-system-packages \
    -r requirements.txt

COPY app.py ./

EXPOSE 8091

HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=180s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8091/health', timeout=5)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8091", "--workers", "1"]