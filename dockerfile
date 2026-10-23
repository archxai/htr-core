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

COPY pyproject.toml readme.md ./
RUN pip install --no-cache-dir --break-system-packages ".[all]"

# Install UI dependencies during build
COPY UI/requirements.txt ./UI/requirements.txt
RUN pip install --no-cache-dir --break-system-packages -r UI/requirements.txt

# Strip caches created during pip install — ~0.5–1 GB savings
RUN rm -rf /root/.cache/pip \
         /root/.cache/huggingface/ \
         /root/.cache/transformers/ \
         /tmp/pip-* \
 && find /usr/local -name "*.pyc" -delete \
 && find /usr/local -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

COPY . .