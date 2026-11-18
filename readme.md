# ArchXAI HTR-Core

Handwritten Text Recognition (HTR) for historical documents. Transcribes images of handwritten text into digital text using the [nafrec](https://github.com/Kansallisarkisto-AI/nafrec) HTR pipeline (RF-DETR detection, latin/cyrillic script classification, TrOCR / PP-OCRv6 recognition).

## Supported Languages

Finnish, Swedish, Estonian and Latvian (each with a TrOCR and a PP-OCRv6 model), Russian (Cyrillic) and a general base model. Cyrillic lines in latin-script documents can be detected and read with the Cyrillic model by ticking "Also detect Cyrillic lines" (API: `cyrillic=true`). See [fullreadme.md](fullreadme.md#supported-languages) for the models and [addinglanguages.md](addinglanguages.md) to add languages.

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
NAFREC_EXTRA=cpu docker compose build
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

## Running Behind a Reverse Proxy (Domain Name)

If you want to access the service via a domain name (e.g., `https://htr.example.com/htr/`), you need to configure a reverse proxy.

### 1. Update Gradio Configuration

Edit `htr-core/UI/ui.py` and add `root_path="/htr"` to the `demo.launch()` call:

```python
demo.launch(
    theme=gr.themes.Ocean(),
    css=get_css_with_theme(),
    server_name="0.0.0.0",
    server_port=7860,
    root_path="/htr",  # Required when behind reverse proxy with path prefix
)
```

### 2. Configure Apache Reverse Proxy

Example Apache configuration for HTTPS with path prefix:

```apache
<IfModule mod_ssl.c>
<VirtualHost *:443>
ServerName htr.example.com
ServerAdmin webmaster@localhost
ErrorLog ${APACHE_LOG_DIR}/error.log
CustomLog ${APACHE_LOG_DIR}/access.log combined
SSLProxyEngine On
ProxyPreserveHost On
ProxyRequests Off
RequestHeader set X-Forwarded-Proto "https"
RequestHeader set X-Forwarded-Port "443"

# Proxy Gradio UI
ProxyPass /htr/ http://192.168.10.192:7860/
ProxyPassReverse /htr/ http://192.168.10.192:7860/

# WebSocket proxy (required for Gradio heartbeat/queue)
RewriteEngine On
RewriteCond %{HTTP:Upgrade} websocket [NC]
RewriteCond %{HTTP:Connection} upgrade [NC]
RewriteRule ^/?(.*) "ws://192.168.10.192:7860/$1" [P,L]

SSLCertificateFile /etc/letsencrypt/live/example.com/fullchain.pem
SSLCertificateKeyFile /etc/letsencrypt/live/example.com/privkey.pem
</VirtualHost>
</IfModule>
```

### 3. Restart Services

```bash
# Rebuild and restart the UI container to pick up the root_path change
cd ../htr-core
docker compose build htr-ui
docker compose up -d htr-ui
```

### 4. Access via Domain

After configuration, access the service at:
- **Web Interface:** `https://htr.example.com/htr/`
- **API:** `https://htr.example.com/htr/` (proxied to port 8081)

## Stopping

```bash
docker compose down
```

To remove everything including cached models:
```bash
docker compose down -v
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

**Images not showing when using domain:**
- Ensure `root_path="/htr"` is set in `ui.py`
- Ensure Apache proxy path matches (`/htr/` in both ProxyPass and root_path)
- Restart the htr-ui container after making changes

## Requirements

- Docker 24+
- Docker Compose 2.20+
- For GPU: NVIDIA GPU with CUDA support
- Preferably a GPU with at least 16Gb of VRAM, if no model VRAM caching then you should be ok with 4-6Gb