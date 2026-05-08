# ArchXAI HTR Core

A high-performance, production-grade Handwritten Text Recognition (HTR) engine designed for the transcription of historical documents. This library combines **RF-DETR** for precise text line detection and **TrOCR** for sequence-to-sequence transcription, featuring a robust asynchronous persistence layer for large-scale archival processing.

The engine is designed to be hardware-agnostic and can be integrated into CLI tools, FastAPI servers, or high-throughput batch processing pipelines.

## 🚀 Features

- **Identity Guard (SHA256)**: Implements content-addressable tracking. The system hashes images before processing to skip AI inference for files already present in the database, saving massive GPU/CPU resources.
- **State-Aware Processing**: Integrated tracking of document lifecycles (Detection $\rightarrow$ Recognition $\rightarrow$ Finished) via a dedicated processing status machine.
- **Automatic Language Mapping**: Simple language names (e.g., "Finnish") are automatically mapped to specific HuggingFace model repositories (Kansallisarkisto).
- **Multi-Language Support**: Pre-configured for Finnish, Swedish, Estonian, and Latvian.
- **Deep CPU Optimizations**: 
    - **Dynamic Quantization (int8)**: Reduces model size and increases inference speed on CPUs.
    - **Smart Thread Management**: Capped at 32 threads to optimize throughput and prevent synchronization overhead on high-core virtual servers.
    - **BetterTransformer Integration**: Utilizes `optimum` kernels for faster Transformer inference.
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
git clone https://github.com/your-username/htr-core.git
cd htr-core
pip install -e .
```

### 3. Database Deployment (Strongly Recommended)
To unlock the **Identity Guard**, **Rerun logic**, and **Processing Status** features, the use of the `db-core` repository is strongly encouraged. Or set up your own Postgres database manually and alter the .env file and possible other required settings accordingly.

**Deploy via `db-core`:**
The database is provided as a Dockerized solution including **PostgreSQL 18** and **Adminer** (a web-based GUI for database management).

1. Clone the private database repository: [github.com/archxai/db-core](https://github.com/archxai/db-core).
2. Run `docker-compose up -d`.
3. If needed access the adminer to see the database 'GUI' via `http://localhost:8080`.

> **Note:** For full details on the database schema, table relations (Documents, Pictures, Texts, Metadata), and initialization scripts, please refer to the `db-core` repository.

### 4. Environment Configuration
Check (or create if not exist) a `.env` file in the `htr-core` root with below settings to connect this HTR engine to your Dockerized database:
```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=archxai_db
DB_USER=archxai_user
DB_PASS=archxai_pass123

# App Settings
LOG_LEVEL=INFO
```

---

## 💻 Usage

### Option A: Command Line Interface (CLI)
#### Created only for reference
The CLI orchestrates the full pipeline: **Identity Check $\rightarrow$ Detection $\rightarrow$ Transcription $\rightarrow$ DB Persistence**.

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
| `--rerun` | Force re-processing; overwrite DB records | `False` |
| `--doc-type` | Category for DB record | `Historical_Manuscript` |

#### 📝 Example Execution Output

**Standard Pipeline Run (with Identity Guard skipping):**
```text
[*] Connecting to ArchXAI PostgreSQL database via .env config...
[+] Database connection successful.

>>> Processing: page_01.jpg
[S] Image already processed. Skipping AI inference.
```

**Forcing Re-processing with `--rerun`:**
```text
[*] Connecting to ArchXAI PostgreSQL database via .env config...
[+] Database connection successful.

==================================================
PROCESSING PIPELINE START
==================================================
>>> Processing: Estonia.jpg
2026-05-08 08:08:51,635 - htr_core.db - INFO - Cleared previous data for hash 6439d92026...
[*] --rerun active: Cleared previous records for Estonia.jpg
2026-05-08 08:08:52,444 - htr_core - INFO - Detection completed in 0.792s. Found 24 lines.
...
2026-05-08 08:09:14,526 - htr_core - INFO - PERFORMANCE REPORT
2026-05-08 08:09:14,526 - htr_core - INFO - Total Time:        22.875s
2026-05-08 08:09:14,526 - htr_core - INFO - Lines per second:  1.09 lines/s
[+] Successfully processed: Estonia.jpg
```

### Option B: Python Library Integration
```python
from htr_core import HTRStandaloneProcessor
from PIL import Image

# Initialize processor (Auto-optimizes threads and batch size based on device)
processor = HTRStandaloneProcessor(language="Finnish", device="cuda")

# Load and process
img = Image.open("document.jpg").convert("RGB")
results = processor.process(img)

for line in results:
    print(f"Line {line.line_number} [{line.bbox}]: {line.text}")
```

---

## 📁 Project Structure

```text
htr-core/
├── pyproject.toml          # Package metadata and dependencies
├── README.md               # Project documentation
├── cli.py                  # Async orchestrator and CLI wrapper
└── htr_core/               # Core library source code
    ├── __init__.py         # Package entry point
    ├── core.py             # HTR Engine, Model Logic, and Graph Ordering
    └── database.py         # Asyncpg Handler & Identity Guard logic
```

## ⚙️ Technical Specifications

- **Line Detection**: `RFDETRSeg2XLarge` (DINOv2 Backbone).
- **Transcription**: `VisionEncoderDecoderModel` (TrOCR).
- **Database Backend**: PostgreSQL 18-alpine (via `db-core` Docker).
- **Concurrency**: Hybrid Async I/O (DB) and Synchronous compute (PyTorch).
- **CPU Parallelism**: Capped at 32 threads for virtualized hardware optimization.
- **Memory Management**: Employs `torch.inference_mode()` and dynamic `qint8` quantization.
- **Positional Interpolation**: ViT embedding patches applied to handle non-square aspect ratios.

## 📜 License
[Specify your license, e.g., MIT]
```