FROM pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    HF_HOME=/root/.cache/huggingface \
    CUDA_HOME=/usr/local/cuda

# 1. Install system dependencies including NVIDIA GPU support
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 2. Install nvidia-curand (required for ONNX Runtime GPU)
RUN pip install --no-cache-dir --break-system-packages nvidia-curand

COPY requirements.txt ./

# 3. Install Python dependencies
RUN python -m pip install \
    --no-cache-dir \
    --break-system-packages \
    -r requirements.txt

# 4. Pre-load CUDA libraries for ONNX Runtime
RUN python3 << 'EOF'
import onnxruntime as ort
print('ONNX Runtime:', ort.__version__)
print('Available providers:', ort.get_available_providers())
try:
    ort.preload_dlls(directory="")
    print('CUDA/cuDNN libraries preloaded successfully')
except AttributeError:
    print('Note: ort.preload_dlls not available in this version')
except Exception as e:
    print(f'Warning: Could not preload CUDA libraries: {e}')
EOF

# 5. Verify GPU support
RUN python3 << 'EOF'
import torch
import onnxruntime as ort
import sys

print('PyTorch version:', torch.__version__)
print('PyTorch CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('PyTorch CUDA version:', torch.version.cuda)
print('ONNX Runtime version:', ort.__version__)
print('Available ORT providers:', ort.get_available_providers())

if 'CUDAExecutionProvider' not in ort.get_available_providers():
    print('WARNING: CUDAExecutionProvider not available - GPU inference will not work')
    sys.exit(1)
else:
    print('SUCCESS: CUDAExecutionProvider is available')
EOF

COPY app.py ./

EXPOSE 8091

HEALTHCHECK --interval=30s --timeout=10s --retries=5 --start-period=180s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8091/health', timeout=5)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8091", "--workers", "1"]