db-core/readme.md
```

```markdown
# ArchXAI DB-Core

Database and storage infrastructure for the ArchXAI HTR and OCR pipelines.

## What It Does

- **PostgreSQL Database**: Stores document metadata, HTR results, text lines with bounding boxes, detected languages, and processing status.
- **SeaweedFS (S3 Compatible)**: High-performance object storage for original and processed images using content-addressable storage (SHA256).
- **Language Detection Service**: Automatic language identification for transcribed text.
- **Image Enhancement Service**: Intelligent image preprocessing for optimal HTR results.
- **Metadata Extraction Service**: Extracts image metadata including EXIF data, file properties, and color information.

## Quick Start

```bash
# Navigate to db-core directory
cd db-core

# Start infrastructure
docker compose up -d

# Verify services are running
docker compose ps
```

## Access Services

### Host Ports (Direct Access)

| Service | URL | Credentials / Notes |
|---------|-----|----------------------|
| Database (Adminer) | http://localhost:8080 | DB_USER/DB_PASSWORD from .env |
| Storage (S3 API) | http://localhost:9000 | Use S3 client with .env credentials |
| Storage (Admin UI) | **REMOVED** | ⚠️ Security risk - see below |

> **⚠️ Security Warning**: SeaweedFS Filer UI (formerly port 9001) has **no authentication by default**. It has been removed from the default configuration. Anyone accessing that port could browse, download, or delete all files.
>
> **For file browsing, use a secure S3 client instead:**
> - AWS CLI: `aws s3 ls s3://archxai-images --endpoint-url http://localhost:9000`
> - MinIO Client: `mc ls archxai/archxai-images`
> - Cyberduck/WinSCP with S3 credentials from .env

### Docker Network Services (Internal Only)

These services are **NOT exposed to the host machine**. They run entirely in the Docker network and are accessed by htr-core and other services using container names.

| Service | Docker Network URL | Used By |
|---------|-------------------|---------|
| Language Detection | `http://langdetect-archxai/detectlanguage` | htr-core |
| Image Enhancement | `http://image-enhance-archxai/preprocess` | htr-core |
| Metadata Extraction | `http://metadata-archxai/extract` | Reserved for future |
| Data Retriever API | `http://data_retriever:8000` | External clients |

To access these services from the host (for debugging), re-enable their ports in `docker-compose.yaml`:

```yaml
# In docker-compose.yaml, add ports back like this:
services:
  langdetect-archxai:
    ports:
      - "${LANGDETECT_PORT:-8101}:80"
```

## Microservices (Docker Network)

These microservices run **inside the Docker network only**. They are accessed by other services (like htr-core) using container names.

### Language Detection Service

Automatic language identification for transcribed text.

```bash
# Health check (from inside Docker network)
curl http://langdetect-archxai:80/health

# Detect language (from inside Docker network)
curl -X POST http://langdetect-archxai:80/detectlanguage \
-H "Content-Type: application/json" \
-d '{"text": "Tämä on suomea"}'
```

### Image Enhancement Service

Intelligent image preprocessing for historical manuscripts.

**Preprocessing Methods:**
| Method | Description |
|--------|-------------|
| `auto` | Auto-detect best method based on image quality (recommended) |
| `denoise` | Light non-local means denoising |
| `denoise_strong` | Stronger denoising for very noisy documents |
| `clahe` | Light CLAHE for contrast enhancement |
| `stretch` | Mild histogram normalization |
| `none` | No preprocessing |

```bash
# Health check (from inside Docker network)
curl http://image-enhance-archxai:80/health

# Preprocess image (from inside Docker network)
curl -X POST http://image-enhance-archxai:80/preprocess \
-H "Content-Type: application/json" \
-d '{"image_base64": "...", "method": "auto"}'

# Analyze image quality
curl -X POST http://image-enhance-archxai:80/analyze \
-H "Content-Type: application/json" \
-d '{"image_base64": "..."}'

# Enhance image (post-inference)
curl -X POST http://image-enhance-archxai:80/enhance \
-H "Content-Type: application/json" \
-d '{"image_base64": "...", "method": "contrast"}'
```

**Enhancement Methods (post-inference):**
| Method | Description |
|--------|-------------|
| `default` | No enhancement |
| `contrast` | CLAHE contrast enhancement |
| `binary` | Adaptive threshold binarization |
| `sharpen` | Sharpening filter |
| `denoise` | Denoising |
| `upscale` | 2x upscaling |

### Metadata Extraction Service

Extracts comprehensive metadata from uploaded images.

```bash
# Health check (from inside Docker network)
curl http://metadata-archxai:80/health

# Extract metadata (from inside Docker network)
curl -X POST http://metadata-archxai:80/extract \
-F "file=@document.jpg"
```

**Extracted fields:** file_size_bytes, image_width, image_height, mime_type, original_filename, exif_make, exif_model, exif_datetime, color_mode, bit_depth, raw_exif_data

## Stop & Clean

```bash
# Stop services
docker compose down

# Remove all data (careful!)
# Only use this if all database data & storage data needs to be wiped.
docker compose down -v
rm -rf ./dbdata ./minio_data
```

## Environment Variables

Check and configure `.env`. Note that while variable names retain the `MINIO_` prefix for compatibility with Python code, the backend is now SeaweedFS.

```env
# =============================================================================
# GENERAL
# =============================================================================
TZ=UTC

# =============================================================================
# DATABASE (PostgreSQL)
# =============================================================================
DB_USER=archxai_user
DB_PASSWORD=archxai_pass123
DB_NAME=archxai_db
DB_DATA_PATH=./dbdata

# Host port for PostgreSQL (container port is always 5432)
POSTGRES_PORT=5432

# =============================================================================
# ADMINER (Database GUI)
# =============================================================================
# Host port for Adminer web interface
ADMINER_PORT=8080

# =============================================================================
# S3 STORAGE (SeaweedFS)
# =============================================================================
MINIO_ROOT_USER=archxai_admin
MINIO_ROOT_PASSWORD=archxai_secure_password_123
MINIO_DATA_PATH=./minio_data

# Host ports for MinIO/S3
MINIO_S3_PORT=9000
MINIO_UI_PORT=9001

# =============================================================================
# DEBUG PORTS (optional - commented out by default)
# =============================================================================
# Uncomment if you need host access for debugging:
# LANGDETECT_PORT=8101
# IMAGE_ENHANCE_PORT=8102
# METADATA_PORT=8103
# DATA_RETRIEVER_PORT=8000
```

## Database Schema

The schema follows a **Region→Line Architecture** based on RF-DETR detection:

```
Documents
└── Pictures (SHA256 hash, storage key)
    └── Pictures_Metadata (image metadata, EXIF data)
└── Texts (HTR transcription results)
├── Text_Segments (text regions, class_id=1)
│       └── polygon_coords (JSONB): Full region boundary
│       └── line_count: Denormalized child line count
│
├── Text_Lines (individual lines, class_id 2-5)
│       ├── polygon_coords (JSONB): Exact line boundary
│       ├── orientation: upright | upside_down | rotated_cw | rotated_ccw
│       └── line_segment_id → parent Text_Segments
│
├── Text_Language_Detections (detected languages)
└── Processing_Status (pipeline tracking)
```

### Table Descriptions

| Table | Description |
|-------|-------------|
| **Documents** | Top-level grouping for related images |
| **Pictures** | Image metadata with SHA256 content-addressable storage |
| **Pictures_Metadata** | Comprehensive image metadata (EXIF, file properties, color info) |
| **Texts** | HTR/OCR transcription results with confidence scores |
| **Text_Segments** | Text regions detected by RF-DETR (class_id=1). Contains parent polygon boundaries |
| **Text_Lines** | Individual text lines with exact polygon boundaries and orientation |
| **Text_Language_Detections** | Detected languages with confidence rankings |
| **Processing_Status** | Pipeline status tracking (Pending → Processing → Completed/Failed) |

### Polygon Storage

Both `Text_Segments` and `Text_Lines` store exact polygon boundaries as JSONB:

```json
[[x1, y1], [x2, y2], [x3, y3], [x4, y4], ...]
```

This enables:
- Accurate line boundary reproduction
- Proper visualization with polygon overlays
- Support for rotated and non-rectangular text detection

### Line Orientation

RF-DETR detects text lines with four orientation classes:

| Orientation | RF-DETR class_id | Description |
|-------------|------------------|-------------|
| `upright` | 2 | Normal horizontal text |
| `upside_down` | 3 | Text rotated 180° |
| `rotated_cw` | 4 | Text rotated 90° clockwise |
| `rotated_ccw` | 5 | Text rotated 90° counter-clockwise |

## Mermaid diagram generated from ArchXAI-db-schema.sql

```mermaid

erDiagram
    %% LEVEL 1 & 2: BASE ENTITIES
    LANGUAGES ||--o{ TEXT_LANGUAGE_DETECTIONS : "lang_code"
    KEYWORDS ||--o{ DOCUMENT_KEYWORDS : "keyword_id"
    
    DOCUMENTS ||--o{ PICTURES : "document_id"
    DOCUMENTS ||--o{ TEXTS : "document_id"
    DOCUMENTS ||--o{ PROCESSING_STATUS : "document_id"
    DOCUMENTS ||--o{ METADATA_GENERAL : "document_id"
    DOCUMENTS ||--o{ DOCUMENT_KEYWORDS : "document_id"

    %% LEVEL 3: PICTURES & METADATA
    PICTURES_METADATA ||--o| PICTURES : "metadata_id"
    PICTURES ||--o{ TEXTS : "picture_id"

    %% LEVEL 4: TEXTS & SEGMENTS
    TEXTS ||--o{ TEXT_SEGMENTS : "text_id"
    TEXTS ||--o{ TEXT_LINES : "text_id"
    TEXTS ||--o{ TEXT_LANGUAGE_DETECTIONS : "text_id"
    TEXTS ||--o{ PROCESSING_STATUS : "text_id"
    TEXTS ||--o{ METADATA_ENTITIES : "text_id"
    TEXTS ||--o{ METADATA_SENSITIVE : "text_id"
    TEXTS ||--o{ SENTIMENT_ANALYSIS : "text_id"

    %% LEVEL 5: LINE HIERARCHY
    TEXT_SEGMENTS ||--o{ TEXT_LINES : "line_segment_id"

    DOCUMENTS {
        serial document_id PK
        varchar document_type
        timestamp created_at
    }

    PICTURES_METADATA {
        serial metadata_id PK
        bigint file_size_bytes
        int image_width
        int image_height
        varchar mime_type
        varchar original_filename
        jsonb raw_exif_data
        varchar preprocessing_method
    }

    PICTURES {
        serial picture_id PK
        int document_id FK
        int metadata_id FK
        char sha256_hash
        text file_path
    }

    TEXTS {
        serial text_id PK
        int document_id FK
        int picture_id FK
        text original_raw_text
        text corrected_text
        real confidence_score
        varchar detected_language_code
        jsonb model_details
    }

    TEXT_SEGMENTS {
        serial segment_id PK
        int text_id FK
        jsonb polygon_coords
        int line_count
        real bbox_area
    }

    TEXT_LINES {
        serial line_id PK
        int text_id FK
        int segment_id FK
        text line_text
        jsonb polygon_coords
        text_line_orientation orientation
    }

    TEXT_LANGUAGE_DETECTIONS {
        serial detection_id PK
        int text_id FK
        varchar lang_code FK
        real confidence
    }

    PROCESSING_STATUS {
        int document_id PK, FK
        processing_status status
        varchar current_stage
        text error_log
    }
```


## Troubleshooting

```bash
# Check logs
docker compose logs postgres-archxai
docker compose logs minio-archxai
docker compose logs langdetect_archxai
docker compose logs image_enhance_archxai
docker compose logs metadata_archxai

# Verify database connection (from container)
docker exec -it archxai_db psql -U archxai_user -d archxai_db -c "\dt"

# Test microservice health (from container)
docker exec -it archxai_db curl http://langdetect-archxai:80/health
docker exec -it archxai_db curl http://image-enhance-archxai:80/health

# Access database from host
psql -h localhost -p 5432 -U archxai_user archxai_db

# Access Adminer from browser
# http://localhost:8080
```

# Technical details
[For more technical details](technicalreadme.md)