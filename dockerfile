# Use the latest PyTorch image with CUDA support
FROM pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean \
    && rm -rf /var/cache/apt/archives/*

# ✅ LISÄÄ TÄMÄ - Luo hakemistot ENNEN mitään muuta
RUN mkdir -p /root/.cache/huggingface && \
    mkdir -p /app/htr_models && \
    mkdir -p /app/cyrillic_models && \
    mkdir -p /app/testfiles && \
    mkdir -p /app/images && \
    mkdir -p /app/results && \
    mkdir -p /app/output && \
    chmod -R 777 /root/.cache/huggingface && \
    chmod -R 777 /app/htr_models && \
    chmod -R 777 /app/cyrillic_models && \
    chmod -R 777 /app/testfiles && \
    chmod -R 777 /app/images && \
    chmod -R 777 /app/results && \
    chmod -R 777 /app/output

# ✅ KORJAUS: Kopioi KAIKKI ensin, sitten vasta asenna
COPY . .

# Asenna CPU fallback ensin
RUN pip install --no-cache-dir --break-system-packages ".[all]"

# ✅ LISÄÄ TÄMÄ - Asenna UI:n omat riippuvuudet (gradio, requests)
RUN pip install --no-cache-dir --break-system-packages -r UI/requirements.txt

# Yritä GPU:ta, mutta älä anna virheen kaataa buildiä
RUN pip install --no-cache-dir --break-system-packages "onnxruntime-gpu>=1.15.0" || true

# Strip caches created during pip install
RUN rm -rf /root/.cache/pip \
         /root/.cache/transformers/ \
         /tmp/pip-* \
 && find /usr/local -name "*.pyc" -delete \
 && find /usr/local -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true