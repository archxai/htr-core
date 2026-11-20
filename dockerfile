# ==============================================================================
# ArchXAI HTR-Core Dockerfile
# ==============================================================================
# Inference runs in nafrec (RF-DETR / Paddle detection, script classification,
# TrOCR / PP-OCRv6 recognition). NAFREC_EXTRA selects nafrec's onnxruntime
# backend: gpu (CUDA 13, default), gpu-cu12, gpu-optimum, cpu, cpu-openvino.
# The gpu image also runs on machines without a GPU (nafrec falls back to cpu).

FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime

ARG NAFREC_EXTRA=gpu
ARG NAFREC_VERSION=">=0.4.1,<0.5"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_CACHE=/root/.cache/huggingface/hub \
    DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda

WORKDIR /app

# 1. System dependencies (OpenCV, torchvision image decoding)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    zlib1g \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

RUN mkdir -p /root/.cache/huggingface /app/images /app/output /tmp/htr && \
    chmod -R 777 /root/.cache/huggingface /app /tmp/htr

# 2. Pre-download models (cached as a layer until languages.json changes)
COPY languages.json download_models.py ./
RUN pip install --no-cache-dir --break-system-packages "huggingface-hub>=1.0" && \
    python3 download_models.py

# 3. nafrec (installed before the project so that code changes don't reinstall it)
#    For the CUDA 13 extras, also install the CUDA libraries ONNX Runtime's CUDA
#    provider links against (curand, cufft, cudart, nvrtc, cuDNN). PyTorch no
#    longer pulls these in, and without them the provider fails to load at
#    runtime with "libcurand.so.10: cannot open shared object file".
RUN case "${NAFREC_EXTRA}" in \
      gpu|gpu-optimum) ORT_CUDA="onnxruntime-gpu[cuda,cudnn]" ;; \
      *) ORT_CUDA="" ;; \
    esac && \
    pip install --no-cache-dir --break-system-packages \
      "nafrec[${NAFREC_EXTRA}]${NAFREC_VERSION}" ${ORT_CUDA}

# 4. Project
COPY . .
RUN pip install --no-cache-dir --break-system-packages ".[all]" && \
    pip install --no-cache-dir --break-system-packages -r UI/requirements.txt

# 5. Verify the runtime: nafrec imports, and the GPU images have the CUDA provider
RUN python3 -c "import torch, onnxruntime as ort, nafrec; \
from importlib.metadata import version; \
print('nafrec:', version('nafrec')); \
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda); \
print('ONNX Runtime:', ort.__version__, ort.get_available_providers()); \
assert '${NAFREC_EXTRA}'.startswith('cpu') or 'CUDAExecutionProvider' in ort.get_available_providers(), \
'ONNX Runtime CUDAExecutionProvider is unavailable'"

RUN rm -rf /root/.cache/pip /tmp/pip-* \
    && find / -xdev -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null || true

EXPOSE 8081

CMD ["python", "api.py"]
