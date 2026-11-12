# ==============================================================================
# ArchXAI HTR-Core Dockerfile
# ==============================================================================

# PyTorch image with CUDA 13.2 and cuDNN 9.
# ONNX Runtime 1.30.x uses CUDA 13.0 and cuDNN 9.x.
# Using CUDA 13.x base image for ONNX Runtime GPU compatibility.
FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime


# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_CACHE=/root/.cache/huggingface/hub \
    DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda

WORKDIR /app


# 1. Install system dependencies
# Install required libraries for image processing and PDF reading.
# zlib1g is required by cuDNN 9 on Linux.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    poppler-utils \
    zlib1g \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean


# 2. Create required directories and set permissions
# This ensures the application can write to caches and results.
RUN mkdir -p /root/.cache/huggingface \
    /app/htr_models \
    /app/cyrillic_models \
    /app/testfiles \
    /app/images \
    /app/results \
    /app/output && \
    chmod -R 777 /root/.cache/huggingface /app


# 3. Pre-load models
# Copy only the files required for downloading the models first.
# This allows Docker to cache the downloaded models when source code changes.
COPY languages.json .
COPY download_models.py .


# Install Hugging Face Hub and download the models.
RUN pip install --no-cache-dir --break-system-packages huggingface-hub && \
    python3 download_models.py && \
    rm download_models.py


# 4. Copy project files
COPY . .


# 5. Install project dependencies
RUN pip install --no-cache-dir --break-system-packages ".[all]"


# Install UI-specific dependencies
RUN pip install --no-cache-dir --break-system-packages \
    -r UI/requirements.txt


# 6. Install ONNX Runtime GPU
#
# Project dependencies may already have installed the CPU version of
# ONNX Runtime. Remove both variants first so only the GPU package remains.
RUN pip uninstall -y onnxruntime onnxruntime-gpu || true

RUN pip install --no-cache-dir --break-system-packages \
    "onnxruntime-gpu[cuda,cudnn]>=1.30,<1.31"

# Varmista että kaikki NVIDIA CUDA 13 -paketit ovat asennettu
RUN pip install --no-cache-dir --break-system-packages nvidia-curand


# 7. Verify the installed GPU runtimes
#
# Import PyTorch first so that its CUDA and cuDNN libraries are loaded before
# ONNX Runtime checks its CUDA execution provider.
RUN python3 -c "import torch; import onnxruntime as ort; \
print('PyTorch:', torch.__version__); \
print('PyTorch CUDA:', torch.version.cuda); \
print('ONNX Runtime:', ort.__version__); \
print('ONNX Runtime device:', ort.get_device()); \
print('ONNX Runtime providers:', ort.get_available_providers()); \
assert torch.version.cuda is not None, 'PyTorch CUDA support is unavailable'; \
assert 'CUDAExecutionProvider' in ort.get_available_providers(), 'ONNX Runtime CUDAExecutionProvider is unavailable'"


# 8. Final cleanup
RUN rm -rf /root/.cache/pip \
    /tmp/pip-* \
    && find /usr/local -name "*.pyc" -delete \
    && find /usr/local -name "__pycache__" -type d -exec rm -rf {} + \
       2>/dev/null || true


# Expose API port
EXPOSE 8081


# Start API server
CMD ["python", "api.py"]