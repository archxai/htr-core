# htr-core-main/dockerfile
# CPU-optimized Dockerfile for htr-core
# Uses Python 3.12 with CPU-only PyTorch and ONNX Runtime

FROM python:3.12-slim

WORKDIR /app

# Set environment variables for CPU optimization
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONFAULTHANDLER=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    TF_NUM_INTEROP_THREADS=4 \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_DOWNLOAD_TIMEOUT=300

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create necessary directories with proper permissions
RUN mkdir -p /root/.cache/huggingface \
    /app/htr_models \
    /app/cyrillic_models \
    /app/testfiles \
    /app/images \
    /app/results \
    /app/output \
    && chmod -R 777 /root/.cache/huggingface \
    /app/htr_models \
    /app/cyrillic_models \
    /app/testfiles \
    /app/images \
    /app/results \
    /app/output

# Copy project files
COPY pyproject.toml ./
COPY readme.md ./
COPY fullreadme.md ./
COPY addinglanguages.md ./
COPY api.py ./
COPY cli.py ./
COPY languages.json ./

# Copy htr_core package
COPY htr_core/ ./htr_core/

# Copy UI
COPY UI/ ./UI/

# Copy Cyrillic recognition code for local development
COPY cyrillic-recognition/ ./cyrillic-recognition/

# Install PyTorch CPU version first
RUN pip install --no-cache-dir --break-system-packages \
    torch==2.5.1 \
    torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Install ONNX Runtime CPU version
RUN pip install --no-cache-dir --break-system-packages \
    onnxruntime==1.19.2

# Install core dependencies
RUN pip install --no-cache-dir --break-system-packages \
    "transformers==5.1.0" \
    "huggingface-hub>=1.3.0,<2.0.0" \
    "rfdetr>=0.1.0" \
    "Pillow>=10.0.0,<13.0.0" \
    "opencv-python-headless>=4.10.0,<5.0.0" \
    "shapely>=2.0.0" \
    "asyncpg>=0.28.0" \
    "minio>=7.0.0" \
    "python-dotenv>=1.0.0" \
    "fastapi>=0.115.0" \
    "python-multipart>=0.0.20" \
    "uvicorn[standard]>=0.34.0" \
    "httpx>=0.24.0" \
    "pydantic>=2.0.0" \
    "numpy>=1.26.0,<2.0.0" \
    "pydantic-settings>=2.0.0"

# Install optional dependencies
RUN pip install --no-cache-dir --break-system-packages \
    "pyngrok>=7.0.0" || true

# Install UI requirements
RUN pip install --no-cache-dir --break-system-packages \
    -r UI/requirements.txt

# Strip caches to reduce image size
RUN rm -rf /root/.cache/pip \
         /tmp/pip-* \
    && find /usr/local -name "*.pyc" -delete \
    && find /usr/local -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# Health check
HEALTHCHECK --interval=30s --timeout=30s --retries=5 --start-period=120s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8081/health', timeout=5)" || exit 1

EXPOSE 8081

# Default command - runs the API
CMD ["python", "api.py"]