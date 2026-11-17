# ArchXAI HTR Core - Technical Documentation

A production-grade Handwritten Text Recognition (HTR) engine for historical document transcription. Combines RF-DETR for text detection and TrOCR for recognition, with PostgreSQL metadata storage and S3-compatible object storage.

## Table of Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Supported Languages](#supported-languages)
4. [Deployment](#deployment)
5. [Configuration](#configuration)
6. [API Reference](#api-reference)
7. [CLI Usage](#cli-usage)
8. [Environment Variables](#environment-variables)
9. [Production Deployment](#production-deployment)
10. [Troubleshooting](#troubleshooting)

---

## Features

- **Hybrid Storage**: PostgreSQL for metadata, S3-compatible storage (SeaweedFS/MinIO) for images
- **Content-Addressable Storage**: SHA256 hashing prevents duplicate processing
- **Versioned Transcriptions**: Store multiple model results for the same image
- **Dynamic Model Caching**: LRU cache with configurable size (default: 2 models)
- **GPU & CPU Support**: Automatic device detection, ONNX optimization for GPU
- **Adaptive Batching**: Batch size adjusts based on available memory
- **Graph-Based Reading Order**: Correct text sequence regardless of detection order
- **Remote Model Support**: Dedicated microservice for specialized models (e.g., Cyrillic)
- **Async Pipeline**: Non-blocking I/O for database and storage operations
- **Image Preprocessing**: Automatic enhancement (denoise, CLAHE, stretch)
- **Language Detection**: Verifies transcribed text language

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              HTR API (FastAPI)                               │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │  /process   │  │ /languages  │  │  /health    │  │  /metadata  │        │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘        │
└─────────┼────────────────┼────────────────┼────────────────┼────────────────┘
          │                │                │                │
          ▼                ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           HTR Service Layer                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                    HTRStandaloneProcessor                            │    │
│  │  ┌──────────────────┐    ┌──────────────────────────────────────┐   │    │
│  │  │  RF-DETR         │    │  Recognition Backend                 │   │    │
│  │  │  (Segmentation)  │───▶│  ┌────────────┐ ┌────────────┐       │   │    │
│  │  │                  │    │  │ Local ONNX │ │Local PyTorch│      │   │    │
│  │  │                  │    │  └────────────┘ └────────────┘       │   │    │
│  │  │                  │    │  ┌────────────────────────────────┐  │   │    │
│  │  │                  │    │  │ Remote ONNX (Cyrillic API)     │  │   │    │
│  │  │                  │    │  └────────────────────────────────┘  │   │    │
│  │  └──────────────────┘    └──────────────────────────────────────┘   │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                    │                                          │
│         ┌──────────────────────────┼──────────────────────────┐             │
│         ▼                          ▼                          ▼             │
│  ┌─────────────┐          ┌─────────────┐          ┌─────────────┐         │
│  │  SeaweedFS  │          │  PostgreSQL │          │  LangDetect │         │
│  │  (S3 API)   │          │  (Metadata) │          │   Service   │         │
│  └─────────────┘          └─────────────┘          └─────────────┘         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Processing Pipeline

1. **Image Input**: Receive image via API or CLI
2. **Hash Calculation**: SHA256 for content-addressable storage
3. **Cache Check**: Skip if already processed (unless `--rerun`)
4. **Preprocessing**: Optional image enhancement (denoise, CLAHE, stretch)
5. **Segmentation**: RF-DETR detects regions and text lines
6. **Recognition**: TrOCR converts line images to text
7. **Language Detection**: Verify transcribed text language
8. **Storage**: Save images to S3 storage, results to PostgreSQL
9. **Visualization**: Generate annotated image with overlays

---

## Supported Languages

| Language | Model Repository | Backend | Format | GPU |
|----------|------------------|---------|--------|-----|
| **Finnish** | `Kansallisarkisto/multicentury-htr-model-onnx` | local-onnx | ONNX | Yes |
| **Swedish** | `Kansallisarkisto/multicentury-htr-model-onnx` | local-onnx | ONNX | Yes |
| **Estonian** | `Kansallisarkisto/estonian-large-handwritten` | local-pytorch | PyTorch | Yes |
| **Latvian** | `Kansallisarkisto/latvian-large-handwritten` | local-pytorch | PyTorch | Yes |
| **Russian** | `Kansallisarkisto/cyrillic-large-handwritten-onnx` | remote-onnx | ONNX | Yes* |
| **General** | `microsoft/trocr-large-handwritten` | local-pytorch | PyTorch | Yes |

*Cyrillic uses a dedicated microservice with its own GPU support

### Backend Types

| Backend | Description | Use Case |
|---------|-------------|----------|
| `local-pytorch` | PyTorch model loaded in main API | Default, most compatible |
| `local-onnx` | ONNX model with CUDA optimization | Faster GPU inference |
| `remote-onnx` | External microservice | Specialized models |

---

## Deployment

### Option 1: Docker Compose (Recommended)

**Docker Compose handles all dependencies and version matching automatically.**

#### CPU Version
```bash
cd htr-core
docker compose build
docker compose up -d
```

#### GPU Version (Requires NVIDIA GPU)
```bash
cd htr-core
docker compose -f docker-compose.yaml -f docker-compose.gpu.yaml build
docker compose -f docker-compose.yaml -f docker-compose.gpu.yaml up -d
```

### Option 2: Local Installation

Use this method for development or custom deployments.

#### Prerequisites
- Python 3.10+
- Docker (for infrastructure services)
- NVIDIA GPU + CUDA 13.2 + cuDNN 9 (optional, for GPU support)

#### Version Requirements

| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.10+ | Required |
| PyTorch | 2.15.0 | Must match container |
| CUDA | 13.2 | Required for GPU support |
| cuDNN | 9.x | Required for GPU support |
| ONNX Runtime | 1.30.x | GPU variant required |

> **Important:** For GPU support, it's recommended to install PyTorch with CUDA 13.2 support. Using a different CUDA version may cause compatibility issues.

#### Step 1: Install System Dependencies
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    poppler-utils \
    zlib1g \
    curl
```

#### Step 2: Install NVIDIA Drivers and CUDA 13.2

If using GPU, install CUDA 13.2:
```bash
# Download and install CUDA 13.2
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-wsl-ubuntu.pin
sudo mv cuda-wsl-ubuntu.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/13.2.0/local_installers/cuda-repo-wsl-ubuntu-x86_64-13-2-local_13.2.0-1_amd64.deb
sudo dpkg -i cuda-repo-wsl-ubuntu-x86_64-13-2-local_13.2.0-1_amd64.deb
sudo apt-get update
sudo apt-get install cuda-toolkit-13-2
```

#### Step 3: Install PyTorch

**CPU Only (no GPU):**
```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
```

**GPU (CUDA 13.2):**
```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
```

> **Note:** PyTorch 2.5.1 with CUDA 12.4 is the closest widely available version to CUDA 13.2. For production with exact version matching, use Docker.

#### Step 4: Install ONNX Runtime GPU

```bash
pip uninstall -y onnxruntime onnxruntime-gpu || true
pip install "onnxruntime-gpu[cuda,cudnn]>=1.18,<1.20"
```

#### Step 5: Install HTR Core
```bash
cd htr-core
pip install -e .
```

#### Step 6: Start Infrastructure

Start the database and storage services:
```bash
cd ../db-core
docker compose up -d postgres minio
```

#### Step 7: Configure Environment
```bash
cd ../htr-core
cp htr_core/.env.example htr_core/.env
```

Edit `htr_core/.env` with your settings:
```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=archxai_db
DB_USER=archxai_user
DB_PASS=archxai_pass123

MINIO_ENDPOINT=localhost:9000
MINIO_ROOT_USER=archxai_admin
MINIO_ROOT_PASSWORD=archxai_secure_password_123
MINIO_BUCKET=archxai-images

LANGDETECT_ENDPOINT=http://localhost:8101/detectlanguage
PREPROCESS_URL=http://localhost:8102/preprocess
```

#### Step 8: Run API
```bash
python api.py
```

---

## Configuration

### Environment Variables

```env
# =============================================================================
# DATABASE (PostgreSQL)
# =============================================================================
DB_HOST=postgres-archxai          # Database host (container name in Docker)
DB_PORT=5432                      # Database port
DB_NAME=archxai_db                # Database name
DB_USER=archxai_user              # Database user
DB_PASS=archxai_pass123           # Database password

# =============================================================================
# OBJECT STORAGE (S3-compatible: SeaweedFS, MinIO, AWS S3)
# =============================================================================
MINIO_ENDPOINT=minio-archxai:9000 # Storage endpoint (container name in Docker)
MINIO_ROOT_USER=archxai_admin     # Storage access key
MINIO_ROOT_PASSWORD=archxai_secure_password_123  # Storage secret key
MINIO_BUCKET=archxai-images       # Bucket name

# =============================================================================
# INTERNAL SERVICES
# =============================================================================
LANGDETECT_ENDPOINT=http://langdetect-archxai/detectlanguage
PREPROCESS_URL=http://image-enhance-archxai/preprocess
PREPROCESSING_ENABLED=true
PREPROCESSING_METHOD=auto

# =============================================================================
# MODEL CACHE
# =============================================================================
HTR_MAX_CACHED_MODELS=2           # Max models in memory (0=disabled)
HF_HOME=/root/.cache/huggingface  # HuggingFace cache location

# =============================================================================
# PERFORMANCE
# =============================================================================
HTR_THREADS=32                    # PyTorch thread count
ONNX_THREADS=16                   # ONNX Runtime thread count
HTR_BATCH_SIZE=8                  # Recognition batch size

# =============================================================================
# DEVICE SELECTION
# =============================================================================
ARCHAI_DEVICE=cuda               # Force device: cpu, cuda, cuda:0, auto

# =============================================================================
# ONNX PROVIDERS (comma-separated)
# =============================================================================
ARCHXAI_ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider

# =============================================================================
# IMAGE PREPROCESSING
# =============================================================================
PREPROCESSING_METHOD=auto         # denoise, denoise_strong, auto, stretch, none
CLAHE_CLIP_LIMIT=1.5
CLAHE_TILE_SIZE=16
DENOISE_STRENGTH=3.0

# =============================================================================
# LOGGING
# =============================================================================
LOG_LEVEL=INFO                    # DEBUG, INFO, WARNING, ERROR
```

### Model Cache Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `HTR_MAX_CACHED_MODELS` | 2 | Number of models to keep loaded. 0 disables caching. |
| `ARCHXAI_DEVICE` | auto | Device selection: `cpu`, `cuda`, `cuda:0`, `auto` |

**Cache Behavior:**
- Models are loaded on first use
- LRU eviction when cache is full
- Active models are not evicted even if cache is full
- Models are reloaded automatically if evicted while in use

---

## API Reference

### Base URL
```
http://localhost:8081
```

### Endpoints

#### POST /process

Transcribe a handwritten document image.

**Request:**
```bash
curl -X POST 'http://localhost:8081/process?lang=finnish&mode=Balanced' \
  -F 'file=@document.jpg'
```

**Query Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `lang` | string | required | Language: finnish, swedish, estonian, latvian, russian, general |
| `mode` | string | Balanced | Inference mode: Fast, Balanced, Accurate |
| `doc_type` | string | Historical_Manuscript | Document category for database |
| `rerun` | bool | false | Force re-process (deletes previous results) |
| `alternative` | bool | false | Store as new result (allow duplicates) |
| `merge_lines` | bool | true | Merge overlapping line detections |

**Response:**
```json
{
  "status": "success",
  "text": "Transcribed text here...",
  "confidence": 0.823,
  "hash": "a5c95bbd6eecd4f886dde1c01f8154c11240ed896c16d3d7c015e320b94483c0",
  "lines": [
    {
      "text": "First line of text",
      "confidence": 0.85,
      "bbox": [0, 10, 500, 30],
      "orientation": "upright"
    }
  ],
  "model_version": "Kansallisarkisto/multicentury-htr-model-onnx",
  "processing_time_ms": 523
}
```

#### GET /languages

List all available languages and their configurations.

**Response:**
```json
[
  {
    "code": "finnish",
    "name": "Finnish",
    "repo_id": "Kansallisarkisto/multicentury-htr-model-onnx",
    "description": "Finnish multi-century HTR (ONNX optimized)"
  }
]
```

#### GET /health

Check service health status.

**Response:**
```json
{
  "status": "healthy",
  "service": "htr-api",
  "version": "1.0.0",
  "languages": ["finnish", "swedish", "estonian", "latvian", "russian", "general"],
  "db_available": true,
  "storage_available": true
}
```

### Inference Modes

| Mode | Confidence Threshold | Speed | Use Case |
|------|---------------------|-------|----------|
| Fast | 0.18 | Fastest | Quick preview |
| Balanced | 0.15 | Medium | Production default |
| Accurate | 0.12 | Slowest | Best accuracy |

---

## CLI Usage

### Basic Usage

```bash
# Process a single image
python cli.py document.jpg --lang finnish

# Process a directory
python cli.py /path/to/images/ --lang estonian

# With options
python cli.py document.jpg --lang swedish --mode Accurate --rerun
```

### Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `input` | Image file or directory (required) | - |
| `--lang` | Language code | finnish |
| `--mode` | Inference mode: Fast, Balanced, Accurate | Balanced |
| `--device` | Device: cpu, cuda, auto | auto |
| `--rerun` | Force re-process | false |
| `--alternative` | Allow multiple results per image | false |
| `--doc-type` | Document category | Historical_Manuscript |
| `--output-dir` | Output directory for results | ./results |
| `--list-langs` | List available languages | - |

### Examples

```bash
# GPU inference
python cli.py document.jpg --lang estonian --device cuda

# CPU inference
python cli.py document.jpg --lang finnish --device cpu

# Force re-process
python cli.py document.jpg --lang latvian --rerun

# Batch processing
python cli.py /images/ --lang swedish --output-dir ./results
```

---

## Production Deployment

### Docker Compose with GPU

```yaml
# docker-compose.prod.yaml
services:
  htr-api:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    environment:
      - HTR_MAX_CACHED_MODELS=2
      - ARCHXAI_DEVICE=cuda
      - LOG_LEVEL=INFO
```

### Environment Variables for Production

```env
# Disable model caching for predictable memory usage
HTR_MAX_CACHED_MODELS=0

# Or increase for better performance
HTR_MAX_CACHED_MODELS=4

# Use GPU
ARCHXAI_DEVICE=cuda

# Optimize ONNX for production
ARCHXAI_ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider

# Reduce logging in production
LOG_LEVEL=WARNING
```

### Health Checks

The API provides health check endpoints for orchestration:

```bash
# Kubernetes readiness probe
curl http://localhost:8081/health

# Kubernetes liveness probe
curl http://localhost:8081/
```

### Scaling Considerations

1. **Model Cache**: Each cached model uses ~2-4GB GPU memory
2. **Concurrent Requests**: Handled via asyncio, thread pool for inference
3. **Database Connections**: Pool size managed by asyncpg (max 20 connections)
4. **Object Storage**: S3-compatible, scales horizontally

### Memory Requirements

| Configuration | RAM | VRAM |
|---------------|-----|------|
| CPU only | 8GB+ | - |
| Single GPU model | 4GB | 4GB |
| Two cached models | 4GB | 8GB |
| Four cached models | 4GB | 16GB |

---

## GPU Support

The HTR Core supports multiple GPU platforms through PyTorch and ONNX Runtime. This chapter documents the current status and configuration for each platform.

### Supported GPU Platforms

| Platform | PyTorch Support | ONNX Runtime Support | Status | Notes |
|----------|-----------------|---------------------|--------|-------|
| **NVIDIA CUDA** | Full | CUDAExecutionProvider | ✅ Production Ready | Primary platform |
| **AMD ROCm** | Full (CUDA API) | ROCMExecutionProvider | ⚠️ Partial | See known issues |
| **Intel Arc/GPUs** | CPU fallback | DmlExecutionProvider | ⚠️ Limited | ONNX only |
| **Apple Silicon** | MPS (partial) | Not supported | ❌ Not implemented | PyTorch only |

---

### NVIDIA CUDA (Recommended)

**Status:** ✅ Production Ready

NVIDIA GPUs are the recommended platform with full support for both PyTorch and ONNX Runtime.

#### Requirements
- NVIDIA GPU with CUDA compute capability 3.5+
- NVIDIA Driver 535+
- CUDA 12.1+ (CUDA 13.2 in Docker container)

#### Configuration

```env
# Force NVIDIA GPU
ARCHXAI_DEVICE=cuda

# Or use specific GPU
ARCHXAI_DEVICE=cuda:0

# ONNX providers (already default)
ARCHXAI_ONNX_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider
```

#### Verification
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

---

### AMD ROCm

**Status:** ⚠️ Partial Support

AMD GPUs are supported through ROCm, which provides a CUDA-compatible API. PyTorch works via the CUDA compatibility layer, and ONNX Runtime has native ROCm support.

#### Requirements
- AMD GPU with ROCm support (RX 6000+, RX 7000 series, Instinct MI series)
- ROCm 5.6+ installed
- Linux (ROCm not available on Windows)

#### Configuration

```env
# Enable ROCm
ARCHXAI_DEVICE=rocm

# ONNX providers
ARCHXAI_ONNX_PROVIDERS=ROCMExecutionProvider,CPUExecutionProvider
```

#### Known Limitations

1. **Memory tracking**: `torch.cuda.memory_allocated()` works but may report differently than NVIDIA
2. **ONNX ROCm provider**: May require specific ONNX Runtime build with ROCm support
3. **Performance**: Slightly lower performance than NVIDIA equivalent due to CUDA translation layer

#### Verification
```bash
# Check ROCm
rocminfo

# Check PyTorch ROCm
python -c "import torch; print(f'ROCm available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0)}')"

# Check ONNX ROCm provider
python -c "import onnxruntime as ort; print('Providers:', ort.get_available_providers())"
```

---



### Intel Arc and Intel GPUs

**Status:** ⚠️ Limited Support

Intel Arc and other Intel GPUs are supported for ONNX Runtime inference via DirectML, but PyTorch will fall back to CPU.

#### Requirements
- Intel Arc GPU (or Intel Data Center GPU)
- Intel GPU driver installed
- Windows or Linux with Intel GPU drivers

#### Configuration

```env
# Enable DirectML for ONNX
ARCHXAI_DEVICE=directml

# ONNX providers
ARCHXAI_ONNX_PROVIDERS=DmlExecutionProvider,CPUExecutionProvider
```

#### Limitations

1. **PyTorch fallback**: Models using `local-pytorch` backend will run on CPU
2. **ONNX only**: Only `local-onnx` backend can use the GPU
3. **Memory management**: Limited GPU memory reporting

#### Supported Languages on Intel GPUs

| Language | Backend | GPU Usable |
|----------|---------|------------|
| Finnish | local-onnx | ✅ Yes |
| Swedish | local-onnx | ✅ Yes |
| Estonian | local-pytorch | ❌ CPU only |
| Latvian | local-pytorch | ❌ CPU only |
| Russian | remote-onnx | ✅ Yes (external service) |
| General | local-pytorch | ❌ CPU only |

#### Verification
```bash
# Check ONNX DirectML
python -c "import onnxruntime as ort; print('Providers:', ort.get_available_providers())"
# Should show: ['DmlExecutionProvider', 'CPUExecutionProvider']
```

---

### Apple Silicon (MPS)

**Status:** ❌ Not Implemented

Apple Silicon GPUs (M1, M2, M3 chips) are not currently supported for inference.

#### Current Status
- **PyTorch**: MPS (Metal Performance Shaders) backend available but not integrated
- **ONNX Runtime**: No MPS provider available

#### What Would Be Needed

1. **PyTorch MPS integration** in `gpu.py`:
```python
def get_optimal_device(...):
    # Check for MPS
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return "mps"
```

2. **ONNX Runtime**: No MPS provider exists. Would need to use CPU or remote inference.

#### Workaround
Use the API server on Apple Silicon with CPU inference, or offload inference to a remote GPU server.

---

### Multi-GPU and Device Selection

#### Automatic Selection
The system automatically selects the best available device:
```python
# Priority order:
# 1. NVIDIA CUDA (if available)
# 2. AMD ROCm (if available)
# 3. Intel DirectML (if available)
# 4. CPU (fallback)
```

#### Manual Selection
```env
# Force specific device
ARCHXAI_DEVICE=cuda:0      # First NVIDIA GPU
ARCHXAI_DEVICE=cuda:1      # Second NVIDIA GPU
ARCHXAI_DEVICE=rocm        # AMD GPU
ARCHXAI_DEVICE=directml    # Intel GPU
ARCHXAI_DEVICE=cpu         # Force CPU
```

#### Environment Variable
```bash
export ARCHXAI_DEVICE=cuda
```

---

### Troubleshooting GPU Issues

#### "CUDA not available"
```bash
# Check NVIDIA driver
nvidia-smi

# Check PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Check ONNX CUDA provider
python -c "import onnxruntime as ort; print('CUDAExecutionProvider' in ort.get_available_providers())"
```

#### "ROCm not detected"
```bash
# Check ROCm installation
rocminfo

# Check amdgpu driver
lsmod | grep amdgpu

# Verify PyTorch sees ROCm
python -c "import torch; print(torch.cuda.is_available())"
```

#### "DirectML not working"
```bash
# Check Windows DirectML
python -c "import onnxruntime as ort; print(ort.get_available_providers())"

# Install DirectML runtime if needed
pip install onnxruntime-directml
```

#### Memory Issues
```bash
# NVIDIA GPU memory
nvidia-smi

# PyTorch memory info
python -c "import torch; print(f'Allocated: {torch.cuda.memory_allocated()/1e9:.2f}GB'); print(f'Reserved: {torch.cuda.memory_reserved()/1e9:.2f}GB')"

# Reduce cache size
HTR_MAX_CACHED_MODELS=1
```

---

### Estimated performance

| Platform | PyTorch Speed | ONNX Speed | Notes |
|----------|---------------|------------|-------|
| NVIDIA RTX 4090 | 100% | 100% | Baseline |
| NVIDIA A100 | 95% | 110% | Better for batch |
| AMD RX 7900 XTX | 85% | 90% | ROCm overhead |
| AMD Instinct MI300 | 90% | 95% | ROCm optimized |
| Intel Arc A770 | N/A | 60% | DirectML limited |
| Apple M3 Max | 70%* | N/A | MPS not integrated |

*Estimated, MPS not currently integrated

---

### Future GPU Support

Possible improvements, not yet scheduled:
1. **Apple Silicon MPS**: Full integration for PyTorch models
2. **ROCm fixes**: Bug fixes for AMD GPU support
3. **Multi-GPU**: Automatic load balancing across multiple GPUs
4. **Intel GPU**: PyTorch support for Intel GPUs (via IPEX)

---

## Troubleshooting

### Common Issues

**"PyTorch backend is closed" error:**
- Model was evicted from cache while in use
- Solution: Increase `HTR_MAX_CACHED_MODELS` or reduce number of different languages used

**"CUDA out of memory":**
- Too many models cached
- Solution: Set `HTR_MAX_CACHED_MODELS=1` or use CPU for some languages

**"Database connection failed":**
- Database container not running
- Solution: `cd ../db-core && docker compose up -d`

**"ONNX Runtime CUDA not available":**
- CUDA version mismatch
- Solution: Use Docker for exact version matching, or ensure CUDA 12.4+ is installed

**Slow inference on CPU:**
- Normal for large models
- Solution: Use GPU version or ONNX models (finnish, swedish)

### Debug Commands

```bash
# View API logs
docker compose logs -f htr-api

# Check GPU availability
docker compose exec htr-api nvidia-smi

# Check model cache status
curl http://localhost:8081/health | jq

# Clear model cache (restart)
docker compose restart htr-api

# Full cache clear
docker compose down && docker compose up -d
```

### Performance Tuning

1. **For throughput**: Increase `HTR_MAX_CACHED_MODELS` to keep more models in memory
2. **For stability**: Set `HTR_MAX_CACHED_MODELS=0` to disable caching
3. **For speed**: Use ONNX models (finnish, swedish) on GPU
4. **For accuracy**: Use PyTorch models (estonian, latvian) with Accurate mode

---

## Project Structure

```
htr-core/
├── api.py                      # FastAPI server
├── cli.py                      # Command-line interface
├── languages.json              # Language configuration
├── docker-compose.yaml         # Docker orchestration (CPU)
├── docker-compose.gpu.yaml     # GPU resources
├── Dockerfile                  # Container build
├── pyproject.toml              # Package metadata
│
├── htr_core/                   # Core library
│   ├── __init__.py
│   ├── core.py                 # HTR processor, segmentation, recognition
│   ├── service.py              # Pipeline orchestrator
│   ├── database.py             # PostgreSQL handler
│   ├── storage.py              # S3-compatible storage handler
│   ├── config.py               # Configuration loading
│   ├── models.py               # Data models
│   ├── exceptions.py           # Custom exceptions
│   ├── recognition.py          # TrOCR recognition, model cache
│   ├── recognition_backends.py # Backend abstraction
│   ├── segmentation.py         # RF-DETR detection
│   ├── processing.py           # Image utilities
│   ├── reading_order.py        # Graph-based ordering
│   ├── gpu.py                  # GPU utilities
│   └── .env.example            # Environment template
│
├── cyrillic-recognition/       # Cyrillic microservice
│   ├── app.py                  # FastAPI server
│   ├── Dockerfile
│   └── requirements.txt
│
└── UI/                         # Web interface
    ├── ui.py                   # Gradio app
    ├── styles.css
    └── theme_config.json
```

---

## License

MIT License

Copyright (c) 2026 ArchXAI project