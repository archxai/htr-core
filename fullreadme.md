# ArchXAI HTR Core

A high-performance, production-grade Handwritten Text Recognition (HTR) engine designed for the transcription of historical documents. This library combines **RF-DETR** for precise text line detection and **TrOCR** for sequence-to-sequence transcription, featuring a robust asynchronous persistence layer and S3-compatible object storage for large-scale archival processing.

The engine is designed to be hardware-agnostic and can be integrated into CLI tools, FastAPI servers, or high-throughput batch processing pipelines.

## 🚀 Features

- **Hybrid Storage Architecture**: Integrates **PostgreSQL** for relational metadata and **MinIO** for binary object storage. This ensures that high-resolution images are stored efficiently in an S3-compatible environment while metadata remains searchable.
- **Identity Guard & CAS**: Implements **Content-Addressable Storage (CAS)**. Images are hashed (SHA256) before processing; the hash serves as the unique key in MinIO and the database, automatically preventing duplicate storage and skipping redundant AI inference.
- **Versioned Transcriptions (`--alternative`)**: Supports multi-model evaluation. Users can process the same image with different language models or versions, storing multiple transcription results for the same image for comparison and quality benchmarking.
- **Dynamic Model Metadata**: Automatically extracts and stores model identifiers (Repo ID, Architecture, and Transformers version) from HuggingFace configurations, ensuring full traceability of every transcription.
- **State-Aware Processing**: Integrated tracking of document lifecycles (Detection $\rightarrow$ Recognition $\rightarrow$ Finished) with an automatic **Orphan Cleanup** mechanism that purges "ghost" documents from the database on startup.
- **Deep CPU & GPU Optimizations**: 
    - **VRAM Protection**: Implements an asynchronous inference lock to prevent Out-of-Memory (OOM) crashes during high-concurrency batch processing.
    - **Dynamic Quantization (int8)**: Reduces model size and increases inference speed on CPUs.
    - **Smart Thread Management**: Capped at 32 threads to optimize throughput on high-core virtual servers.
    - **Adaptive Batching**: Automatically adjusts batch sizes (e.g., 1 for CPU, 16 for GPU) to optimize memory bandwidth.
- **Smart Text Ordering**: A graph-based topological sort using a Directed Acyclic Graph (DAG) ensures text lines are read in the correct logical sequence, regardless of detection order.
- **Variable Image Support**: Custom monkey-patches to ViT embeddings allow the model to handle long, rectangular text lines (1024x192) without distortion.

---

## 🛠 Installation & Setup

### 1. PyTorch Installation
**Critical:** Install PyTorch separately to match your hardware before installing the HTR Core. Visit the [Official PyTorch Page](https://pytorch.org/get-started/locally/).

- **NVIDIA GPU (Example CUDA 12.1):** 
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`
- **CPU Only:** 
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

### 2. Install HTR Core
```bash
git clone https://github.com/archxai/htr-core
cd htr-core
pip install -e .
```

### 3. Infrastructure Deployment (Strongly Recommended)
To unlock the **Identity Guard**, **Alternative Processing**, and **MinIO Storage**, the `db-core` infrastructure is required.

**Deploy via `db-core`:**
The infrastructure is provided as a Dockerized solution including **PostgreSQL 18**, **MinIO (S3)**, and **Adminer**.

1. Clone the infrastructure repository: [github.com/archxai/db-core](https://github.com/archxai/db-core).
2. Run `docker compose up -d`. If you wan't to see the container logs in console directly, run without `-d`. Build if needed with `docker compose up --build` 
3. Access the Adminer DB GUI via `http://localhost:8080` and the MinIO Console via `http://localhost:9001`. Or **replace the localhost** with your server true/internal IP. For example `http://192.168.35.130/9001 `

### 4. Environment Configuration
There should be a `.env` file in the `htr-core` root with the following content to connect the engine to the db-core storate infrastructure (postgres + minio). If not create it:
```env
# Database Configuration
# Note that these credentials are for development purposes only. In production, use environment variables or a secrets manager to store sensitive information securely.
DB_HOST=localhost
DB_PORT=5432
DB_NAME=archxai_db
DB_USER=archxai_user
DB_PASS=archxai_pass123

# --- MinIO Configuration ---
MINIO_ROOT_USER=archxai_admin
MINIO_ROOT_PASSWORD=archxai_secure_password_123
MINIO_DATA_PATH=./minio_data
MINIO_ENDPOINT=localhost:9000     
MINIO_BUCKET=archxai-images      

# App Settings
LOG_LEVEL=INFO
```

---




## 💻 Usage

### Option A: Command Line Interface (CLI)
The CLI orchestrates the full pipeline: **Identity Check $\rightarrow$ MinIO Upload $\rightarrow$ Detection $\rightarrow$ Transcription $\rightarrow$ DB Persistence**.

#### 🚀 Running on GPU (CUDA)
```bash
python cli.py /path/to/images/ --lang Estonian --device cuda --output-dir ./results
```

#### ⚡ Running on CPU (Optimized)
```bash
python cli.py /path/to/images/ --lang Finnish --device cpu --output-dir ./results
```

**Key CLI Arguments:**
| Argument | Description | Default |
| :--- | :--- | :--- |
| `input` | Path to image or directory (Required) | N/A |
| `--lang` | `Finnish`, `Swedish`, `Estonian`, `Latvian` | `Finnish` |
| `--mode` | Confidence: `Fast`, `Balanced`, `Detailed` | `Balanced` |
| `--device` | `cuda` or `cpu` | `None` (Auto) |
| `--rerun` | Force re-process: deletes data from both DB and MinIO | `False` |
| `--alternative`| Allow storing multiple model results for the same image | `False` |
| `--doc-type` | Category for DB record | `Historical_Manuscript` |

#### 📝 Example Execution Output

**Standard Pipeline Run (with Identity Guard skipping):**
```text
[*] Loading HTR models for language: Latvian...
[*] Connecting to ArchXAI PostgreSQL database...
[+] System ready.

>>> Processing: Latvia.jpg
[S] Image already processed. Skipping AI inference.
```

**Running with `--alternative` (Different Model):**
```text
>>> Processing: Latvia.jpg
[*] --alternative active: Checking if this specific model has processed the image...
2026-05-18 15:20:10 - htr_core - INFO - Detection completed...
[+] Successfully processed: Latvia.jpg (Stored as: 35906b9f...jpg)
```

### Option B: API Server (FastAPI)
The FastAPI server provides a RESTful interface to the HTR engine with automatic documentation, language selection, and all pipeline features. The same features than in command line are usable also via API.

#### 🚀 Starting the API Server
```bash
# Activate your Python environment
cd htr-core

# Start the server
python api.py
```

The server will start on `http://0.0.0.0:8081` by default.

#### 🌐 Accessing the Interactive Documentation
Once the server is running, visit the auto-generated interactive API documentation at:

**Swagger UI**: `http://localhost:8081/docs` or again `http://youripaddress/8081/docs`

This interactive interface allows you to:
- View all available endpoints (`/process`, `/health`)
- See parameter descriptions and examples
- Test the API directly from your browser
- Download the API specification in OpenAPI format

#### 📝 Example API Requests

**Process an image (Finnish language, default settings):**
```bash
curl -X 'POST' \
  'http://localhost:8081/process' \
  -H 'accept: application/json' \
  -F 'file=@document.jpg'
```

**Process an image with specific options:**
```bash
curl -X 'POST' \
  'http://localhost:8081/process?lang=Estonian&doc_type=Church_Record&rerun=true' \
  -H 'accept: application/json' \
  -F 'file=@document.jpg'
```

**Check server health:**
```bash
curl -X 'GET' 'http://localhost:8081/health' -H 'accept: application/json'
```

**Key API Query Parameters:**
| Parameter | Description | Default |
| :--- | :--- | :--- |
| `lang` | Language of the text (`Finnish`, `Swedish`, `Estonian`, `Latvian`) | `Finnish` |
| `doc_type` | Document category for database | `Historical_Manuscript` |
| `rerun` | Force re-process: deletes previous DB and MinIO data | `false` |
| `alternative` | Allow storing new results for the same image using a different model version | `false` |

### 🌍 Extending Language Support
The engine is designed to be dynamically extensible. You can add new languages or custom TrOCR models from HuggingFace without modifying the source code.

📖 **See [Adding New Languages](addinglanguages.md)** for the detailed guide on model requirements and how to configure `languages.json`.

### Option C: Web UI (Gradio)
The Gradio web interface provides a user-friendly way to interact with the HTR engine. It connects to the API server and displays results with colored confidence indicators.

#### 🚀 Starting the UI
```bash
# From project root
docker compose up --build -d htr-ui
```

Or run directly with Python:
```bash
cd UI
pip install gradio requests
python ui.py
```

The UI will be available at `http://localhost:7860`.

#### 🎨 Theme Customization
The UI appearance can be customized by editing `UI/theme_config.json`:
- Background colors
- Text colors
- Border colors
- Confidence level colors (green/yellow/orange/red thresholds)
- Accent colors for buttons

Refresh the page after making changes.

#### 📝 UI Features
- Image upload with drag-and-drop
- Language selection
- Document type configuration
- Force re-process option
- Alternative result storage
- Colored confidence indicators
- Line-by-line results with individual confidence scores
- Processing metrics
- Raw JSON response viewer

### Option D: Python Library Integration
```python
from htr_core.service import HTRService
import asyncio

async def main():
    # Initialize service (Connects to DB and MinIO)
    service = HTRService(language="Finnish", device="cuda")
    await service.start()
    
    # Process image
    result = await service.process_image("document.jpg")
    print(f"Transcription: {result['text']}")
    
    await service.stop()

asyncio.run(main())
```

---

## 📁 Project Structure

```text
htr-core/
├── pyproject.toml          # Package metadata and dependencies
├── README.md               # Project documentation
├── cli.py                  # Async orchestrator and CLI wrapper
├── api.py                  # FastAPI server with interactive docs
└── htr_core/               # Core library source code
    ├── __init__.py         # Package entry point
    ├── core.py             # HTR Engine, Model Logic, and Graph Ordering
    ├── service.py          # Pipeline Orchestrator (MinIO + DB + AI)
    ├── storage.py          # MinIO S3 Client Handler
    └── database.py         # Asyncpg Handler & Identity Guard logic
└── UI/                     # Gradio web interface
    ├── ui.py               # Main UI application
    ├── styles.css          # Custom styling
    ├── theme_config.json   # Theme configuration
    ├── requirements.txt    # UI dependencies
    └── README.md           # UI documentation
```

## ⚙️ Technical Specifications

- **Line Detection**: `RFDETRSeg2XLarge` (DINOv2 Backbone).
- **Transcription**: `VisionEncoderDecoderModel` (TrOCR).
- **Storage**: Hybrid PostgreSQL 18 + MinIO (S3-Compatible).
- **Concurrency**: Hybrid Async I/O (DB/Storage) and Synchronous compute (PyTorch).
- **Memory Management**: `asyncio.Lock` for GPU VRAM protection and dynamic `qint8` quantization.
- **Positioning**: ViT embedding patches applied to handle non-square aspect ratios.

## 📜 License
[Specify your license, e.g., MIT / Apache, etc.]