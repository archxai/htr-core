# 🚀 ArchXAI HTR Core - Quick Start

## 🐍 Set Up Your Environment

**Requirement**: Python **3.11+** (required for `transformers` 4.40+ and `tokenizers` compatibility)

### Option A: Python venv (recommended for most users)
```bash
python3.11 -m venv venv  # or python3.12
source venv/bin/activate  # Linux/macOS
# OR on Windows:
venv\Scripts\activate
```

### Option B: Conda (recommended for GPU users)
```bash
conda create -n htr-core python=3.11
conda activate htr-core
# OR
conda create -n htr-core python=3.12
conda activate htr-core
```

> 💡 **Why?** PyTorch dependencies are heavy and version-specific. A clean environment prevents conflicts with system Python packages.

## ✅ Prerequisites

1. **PyTorch** (install *before* other dependencies):
   ```bash
   # GPU (CUDA 12.1)
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   # CPU only
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ```

2. **Infrastructure** (PostgreSQL + MinIO):
   ```bash
   git clone https://github.com/archxai/db-core
   cd db-core
   ```

   **Start the services**:
   ```bash
   docker compose up -d
   # -d = detach (run in background)
   # To see logs in real-time, run without -d
   ```

   **Stop and clean** (when done):
   ```bash
   docker compose down          # Stops containers (keeps data)
   docker compose down -v       # Removes data volumes (destructive!)
   docker compose up --build    # Rebuilds images from scratch
   ```

   **Verify services**:
   - PostgreSQL: `localhost:5432`
   - MinIO Console: `http://localhost:9001`
   - Adminer DB GUI: `http://localhost:8080`

## ⚡ Get Running (3 Commands)

1. **Install the HTR Core**:
   ```bash
   git clone https://github.com/archxai/htr-core
   cd htr-core
   pip install -e .
   ```

2. **Create or modify existing `.env`** with your credentials:
   ```env
   DB_HOST=localhost
   DB_PORT=5432
   DB_NAME=archxai_db
   DB_USER=archxai_user
   DB_PASS=archxai_pass123
   MINIO_ROOT_USER=archxai_admin
   MINIO_ROOT_PASSWORD=archxai_secure_password_123
   MINIO_ENDPOINT=localhost:9000
   ```

3. **Process your first image**:
   ```bash
   # CLI
   python cli.py ./images/ --lang Finnish --device cuda
   
   # OR API
   python api.py  # Then visit http://localhost:8081/docs
   ```

## 🛠️ CLI Examples

### Single Image Processing
```bash
# Basic processing (Finnish, GPU, standard mode)
python cli.py document.jpg --lang Finnish --device cuda

# Full example with all options
python cli.py /path/to/scan.tif \
  --lang Estonian \
  --mode Detailed \
  --device cuda \
  --output-dir ./results \
  --doc-type Church_Record \
  --rerun
```

### Command Options Explained
| Parameter | Description | Example |
|---------|-------------|---------|
| `input` | Path to single image or directory | `document.jpg` |
| `--lang` | Language (`Finnish`, `Swedish`, `Estonian`, `Latvian`) | `--lang Estonian` |
| `--mode` | Processing detail level (`Fast`, `Balanced`, `Detailed`) | `--mode Detailed` |
| `--device` | Hardware (`cuda` or `cpu`) | `--device cuda` |
| `--output-dir` | Save results to directory | `--output-dir ./transcriptions` |
| `--doc-type` | DB document category | `--doc-type Newspaper` |
| `--rerun` | Re-process (delete previous data) | `--rerun` |
| `--alternative` | Store new results (same image) | `--alternative` |

### Batch Processing
```bash
# Process entire directory
python cli.py ./historical_scans/ --lang Latvian --device cpu
```

## 📌 Core Concepts

| Feature | CLI Flag | API Parameter | Description |
|---------|----------|---------------|-------------|
| **Skip duplicates** | (default) | (default) | Uses SHA256 hash to skip already processed images |
| **Force re-run** | `--rerun` | `?rerun=true` | Deletes previous DB/MinIO data |
| **Multi-model results** | `--alternative` | `?alternative=true` | Stores new results for same image |

## 🔗 Key Endpoints
- `POST /process` - Process images via API
- `GET /health` - Check service status
- `GET /languages` - List available languages

## 🌍 Add New Languages
Simply add entries to `languages.json`:
```json
{
  "custom_lang": {
    "repo": "username/model-repo",
    "description": "Custom model"
  }
}
```

No code changes required!

## 📖 Full Documentation
- [Detailed Documentation](fullreadme.md) - Comprehensive guide with examples
- [Adding Languages](addinglanguages.md) - Model requirements and configuration