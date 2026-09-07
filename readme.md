# 🚀 ArchXAI HTR Core

Handwritten Text Recognition API for historical manuscripts.

## 🐳 Quick Start

### 1. Start the needed base infrastructure

Includes PostgreSQL and MinIO for storage, Adminer for managing PostgreSQL, and a language detection service.

```bash
git clone https://github.com/archxai/db-core
cd db-core
docker compose up -d
```

Services should be started and accessible at: (replace `localhost` with your IP if using remote)

| Service | URL | Description |
|---------|-----|-------------|
| PostgreSQL | `localhost:5432` | Database |
| MinIO | `localhost:9000` | Image storage |
| MinIO Console | `http://localhost:9001` | Storage GUI |
| Adminer | `http://localhost:8080` | Database GUI |
| Langdetect API | `http://localhost:8101` | Language detection |

### 2. Configure HTR Core

The repository includes a default `.env` file in `htr_core/` and a `docker-compose.yaml`. These are pre-configured to match the default db-core settings.

> **Note:** If you have modified the db-core `.env` file, update the HTR Core configuration accordingly.

**Environment variables** (`htr_core/.env`):
```env
DB_HOST=postgres
DB_PORT=5432
DB_NAME=archxai_db
DB_USER=archxai_user
DB_PASS=archxai_pass123
MINIO_ROOT_USER=archxai_admin
MINIO_ROOT_PASSWORD=archxai_secure_password_123
MINIO_ENDPOINT=minio:9000
```



### 3. Start Services

#### All services (API + UI + CLI)
```bash
# Build and start htr-api, htr-ui, and htr-cli containers
docker compose up --build -d

# Or use pre-built image (if available)
docker compose up -d
```

#### API only (for real-time processing)
```bash
docker compose up --build -d htr-api
```

#### UI only (Gradio web interface)
```bash
docker compose up --build -d htr-ui
```

#### CLI only (for batch processing)
```bash
docker compose up --build -d htr-cli
```

### 4. Access Services (if started above)

| Service | URL | Description |
|---------|-----|-------------|
| **Swagger** | `http://localhost:8081/docs` | Swagger UI |
| **UI** | `http://localhost:7860` | Gradio web interface |
| **Health** | `http://localhost:8081/health` | Health check |

## 🛠️ Usage

### API (htr-api)

Process images via the REST API:

```bash
# Basic request
curl -X POST 'http://localhost:8081/process?lang=Finnish' \
  -F 'file=@document.jpg'

# With options
curl -X POST 'http://localhost:8081/process?lang=Estonian&doc_type=Church_Record&rerun=true' \
  -F 'file=@document.jpg'
```

### UI (htr-ui)

Open `http://localhost:7860` in a browser. Upload an image, select language, and view recognized text with confidence scores.

### CLI (htr-cli)

Process images via command line:

```bash
# Run with custom arguments
docker compose run --rm htr-cli python cli.py /images \
  --lang Estonian \
  --mode Accurate \
  --doc-type Church_Record

# Force re-process
docker compose run --rm htr-cli python cli.py /images \
  --lang Finnish \
  --rerun

# Alternative mode (store results from different models)
docker compose run --rm htr-cli python cli.py /images \
  --lang Latvian \
  --alternative
```

## 📋 Command Options

| Parameter | Description | Example |
|-----------|-------------|---------|
| `--lang` | Language (`Finnish`, `Swedish`, `Estonian`, `Latvian`) | `--lang Estonian` |
| `--mode` | Inference mode (`Fast`, `Balanced`, `Accurate`) | `--mode Accurate` |
| `--doc-type` | Document category for database | `--doc-type Church_Record` |
| `--rerun` | Re-process (delete previous data) | `--rerun` |
| `--alternative` | Store new results (same image) | `--alternative` |

## 📁 Volume Mounts

| Container | Volume | Access | Description |
|-----------|--------|--------|-------------|
| `htr-api` | `./testfiles:/app/testfiles` | Read/Write | Images for API processing |
| `htr-ui` | `./UI:/app/UI` | Read/Write | UI files |
| `htr-cli` | `./images:/images:ro` | Read-only | Source images for batch processing |

## 🔗 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/process` | Process an image |
| `GET` | `/health` | Check service status |
| `GET` | `/languages` | List available languages |

## 🛑 Stopping

```bash
docker compose down          # Stop containers
docker compose down -v       # Stop and remove volumes (destructive!) but doesn't affect minio or database
```

## 📖 Full Documentation

- [Detailed Documentation](fullreadme.md) - Comprehensive guide with examples
- [Adding Languages](addinglanguages.md) - Model requirements and configuration