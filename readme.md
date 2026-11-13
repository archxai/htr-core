# ArchXAI HTR-Core

Handwritten Text Recognition (HTR) for historical documents. Transcribes images of handwritten text into digital text using AI models.

## Supported Languages

Finnish, Swedish, Estonian, Latvian, Russian (Cyrillic), and general base model supported languages

## Quick Start

### 1. Start Database & Storage

First, start the database services:

```bash
cd ../db-core
docker compose up -d
```

### 2. Build & Run HTR-Core

**CPU Version (slower, no GPU needed):**
```bash
cd ../htr-core
docker compose build
docker compose up -d
```

**GPU Version (faster, requires NVIDIA GPU):**
```bash
cd ../htr-core
docker compose -f docker-compose.yaml -f docker-compose.gpu.yaml build
docker compose -f docker-compose.yaml -f docker-compose.gpu.yaml up -d
```

### 3. Access the Interface

| Service | URL |
|---------|-----|
| Web Interface | http://localhost:7860 |
| API | http://localhost:8081 |
| API Docs | http://localhost:8081/docs |

> **Note:** If accessing from another machine, replace `localhost` with the server's IP address. For example: `http://192.168.1.100:7860`
>
> **Note:** Running under a domain name (e.g., `htr.example.com`) requires additional configuration (reverse proxy, SSL certificates, etc.) and is not covered here.

## Usage

### Web Interface

1. Open http://localhost:7860 (or your server IP)
2. Upload an image of handwritten text
3. Select the language
4. Click "Process"
5. View and copy the transcribed text

### Command Line

```bash
# Process an image
curl -X POST 'http://localhost:8081/process?lang=finnish' \
  -F 'file=@my_document.jpg'

# List available languages
curl http://localhost:8081/languages
```

## Stopping

```bash
docker compose down
```

To remove everything including cached models:
```bash
docker compose down -v
rm -rf htr_models/
```

## Troubleshooting

**Services won't start:**
```bash
# Check if db-core is running
cd ../db-core && docker compose ps

# View htr-api logs
docker compose logs htr-api
```

**GPU not working:**
```bash
# Verify GPU is available
docker compose -f docker-compose.gpu.yaml exec htr-api nvidia-smi
```

**Slow processing:**
Use the GPU version for faster transcription.

## Requirements

- Docker 24+
- Docker Compose 2.20+
- For GPU: NVIDIA GPU with CUDA support
- Preferably a GPU with at least 16Gb of VRAM, if no model VRAM caching then you should be ok with 4-6Gb