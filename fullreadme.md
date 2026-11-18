# ArchXAI HTR Core - Technical Documentation

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Supported Languages](#supported-languages)
- [Deployment](#deployment)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [CLI Usage](#cli-usage)
- [Database Records](#database-records)
- [GPU Support](#gpu-support)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)

---

## Features

- **nafrec inference**: text region and line detection (RF-DETR, or Paddle), latin/cyrillic script classification, TrOCR or PP-OCRv6 recognition and reading order, all from [nafrec](https://github.com/Kansallisarkisto-AI/nafrec)
- **Mixed-script pages**: `cyrillic=true` classifies every line as latin or Cyrillic and sends it to the matching model
- **Hybrid storage**: PostgreSQL (db-core) for results and metadata, S3-compatible storage (SeaweedFS/MinIO) for images
- **Content-addressable storage**: SHA256 hashing prevents duplicate processing
- **Versioned transcriptions**: multiple results for the same image (`alternative=true`)
- **Engine cache**: nafrec engines (language + mode) are kept running, at most `HTR_MAX_ENGINES` at once
- **Image preprocessing** (image-enhance service) and **language detection** (langdetect service)

---

## Architecture

```
HTR API (FastAPI: /process, /languages, /health)          CLI (cli.py)
                     │                                         │
                     ▼                                         ▼
             HTRService (htr_core/service.py)
   ├── image metadata (EXIF, format, ...)  ──────────────► Pictures_Metadata
   ├── image-enhance service (preprocessing)
   ├── EngineRegistry ─► NafrecEngine (one per language + mode)
   │                        └── nafrec.NAFRec: model workers (GPU/CPU) + CPU pool
   │                             detection → script classification → recognition
   ├── langdetect service
   ├── PostgreSQL (db-core): Documents, Pictures, Texts, Text_Segments, Text_Lines, ...
   └── S3 storage: original, preprocessed and boxed images
```

### Processing Pipeline

1. **Image input** via API or CLI; metadata is read from the original file
2. **Hash calculation** (SHA256) and **cache check** (skipped with `rerun` / `alternative`)
3. **Preprocessing** with the image-enhance service (optional)
4. **nafrec**: regions and lines are detected, lines are classified by script (if configured), recognized and put in reading order
5. **Language detection** of the transcribed text
6. **Storage**: images to S3, results to PostgreSQL
7. **Visualization**: boxed image with regions and lines

---

## Supported Languages

Configured in `languages.json` (see [addinglanguages.md](addinglanguages.md)). Each entry is a *profile*: a language with a recognition model and a detector. The UI lists each profile with its name and description.

| Profile | Recognition model | Detection |
|---------|-------------------|-----------|
| `finnish`, `swedish` | `Kansallisarkisto/multicentury-htr-model` (TrOCR) | RF-DETR |
| `finnish_ppocr`, `swedish_ppocr` | `Kansallisarkisto/multicentury-ppocrv6-medium` (PP-OCRv6) | Paddle |
| `estonian` | `Kansallisarkisto/estonian-large-handwritten` (TrOCR) | RF-DETR |
| `estonian_ppocr` | `Kansallisarkisto/estonian-ppocrv6-medium` (PP-OCRv6) | Paddle |
| `latvian` | `Kansallisarkisto/latvian-large-handwritten` (TrOCR) | RF-DETR |
| `latvian_ppocr` | `Kansallisarkisto/latvian-ppocrv6-medium` (PP-OCRv6) | Paddle |
| `russian` | `Kansallisarkisto/cyrillic-large-handwritten` (TrOCR, every line Cyrillic) | RF-DETR |
| `general` | `microsoft/trocr-large-handwritten` (TrOCR) | RF-DETR |

RF-DETR uses `Kansallisarkisto/rfdetr-textline-textregion-detection-2xl`; Paddle uses `PaddlePaddle/PP-OCRv6_medium_det_onnx` for the lines and `PaddlePaddle/PP-DocLayout_plus-L_onnx` for the regions.

`Texts.user_chosen_language` stores the language (`finnish` for both `finnish` and `finnish_ppocr`); the model used is in `Texts.model_version`.

### Cyrillic detection

Instead of a profile for every latin + Cyrillic combination, Cyrillic is an option of each request: with `cyrillic=true` (the "Also detect Cyrillic lines" checkbox in the UI), the writing system of every line is classified with `Kansallisarkisto/cyrillic-latin-textline-classifier`, and Cyrillic lines are read with `Kansallisarkisto/cyrillic-large-handwritten` while the others go to the profile's own model. This works with all latin profiles (TrOCR and PP-OCRv6); `/languages` shows `"cyrillic": "optional"` for them. `russian` reads every line as Cyrillic (`"always"`).

Classification adds a step and, with TrOCR, a second large recognition model on the GPU, so it's off by default. Each profile + mode + Cyrillic setting runs as its own engine.

----------|-------------------|
| **Finnish** | `Kansallisarkisto/multicentury-htr-model` (TrOCR) |
| **Swedish** | `Kansallisarkisto/multicentury-htr-model` (TrOCR) |
| **Estonian** | `Kansallisarkisto/estonian-large-handwritten` (TrOCR) |
| **Latvian** | `Kansallisarkisto/latvian-large-handwritten` (TrOCR) |
| **Russian** | `Kansallisarkisto/cyrillic-large-handwritten` (TrOCR, cyrillic) |
| **General** | `microsoft/trocr-large-handwritten` (TrOCR) |

All profiles share the detection model `Kansallisarkisto/rfdetr-textline-textregion-detection-2xl`. Profiles with both a latin and a cyrillic model also use `Kansallisarkisto/cyrillic-latin-textline-classifier`.

Instead of RF-DETR, a profile (or `_shared`, for all profiles) can use nafrec's Paddle detector with `"detector": "paddle"`: PP-OCRv6 text line detection (`PaddlePaddle/PP-OCRv6_medium_det_onnx`) plus an optional PP-DocLayout layout model for the regions (`PaddlePaddle/PP-DocLayout_plus-L_onnx`). See [addinglanguages.md](addinglanguages.md#detectors).

---

## Deployment

### Docker Compose (Recommended)

Start db-core first (`cd ../db-core && docker compose up -d`), then:

```bash
# GPU (NVIDIA)
docker compose -f docker-compose.yaml -f docker-compose.gpu.yaml build
docker compose -f docker-compose.yaml -f docker-compose.gpu.yaml up -d

# CPU only (the GPU image also works without a GPU)
NAFREC_EXTRA=cpu docker compose build
docker compose up -d
```

The build argument `NAFREC_EXTRA` selects nafrec's ONNX Runtime backend: `gpu` (CUDA 13, default), `gpu-cu12`, `gpu-optimum`, `cpu` or `cpu-openvino`. All models in `languages.json` are downloaded into the image at build time.

### Local Installation

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # or cpu
pip install -e ".[gpu]"        # or .[cpu]
cp htr_core/.env.example htr_core/.env   # adjust DB / storage hosts
python api.py
```

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASS` | | PostgreSQL (db-core) |
| `MINIO_ENDPOINT`, `MINIO_ROOT_USER`, `MINIO_ROOT_PASSWORD`, `MINIO_BUCKET` | | S3 storage |
| `LANGDETECT_ENDPOINT` | `http://langdetect-archxai/detectlanguage` | Language detection service |
| `PREPROCESS_URL` | `http://image-enhance-archxai/preprocess` | Image enhancement service |
| `PREPROCESSING_METHOD` | `auto` | `auto`, `denoise`, `denoise_strong`, `stretch`, `none` |
| `HTR_LANGUAGES_FILE` | `languages.json` | Language profiles |
| `ARCHXAI_DEVICE` | auto | `cpu`, `cuda` or `cuda:N` |
| `NAFREC_GPU_IDS` | all | GPUs for the model workers, e.g. `0,1` |
| `NAFREC_CPU_PROCESSES` | auto | CPU pre/postprocessing processes per engine |
| `NAFREC_OPTIONS` | | Any other nafrec option as JSON, e.g. `{"fp16_rec": true, "split_workers": true}` |
| `HTR_MAX_ENGINES` | 2 | Engines (language + mode) kept running at once |
| `HTR_TMP_DIR` | system temp | Where images are written for nafrec |

Option precedence: models from `languages.json` < environment < the profile's `nafrec_options` < the request's inference mode.

### Engines and memory

Each engine is a running `nafrec.NAFRec`: one model worker per GPU (holding the detection model, the recognizer(s) and the classifier) plus a pool of CPU workers. The first request to a language/mode starts its engine and waits for the models to load. When more than `HTR_MAX_ENGINES` engines would be needed, the least recently used idle engine is stopped first. With 16 GB of VRAM, 2 engines is a safe default; set 1 on small GPUs.

---

## API Reference

Base URL: `http://localhost:8081` (docs at `/docs`).

### POST /process

```bash
curl -X POST 'http://localhost:8081/process?lang=finnish&mode=Balanced' -F 'file=@document.jpg'
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `lang` | string | required | A profile from `languages.json` |
| `mode` | string | Balanced | Fast, Balanced, Accurate |
| `doc_type` | string | Historical_Manuscript | Document category for database |
| `rerun` | bool | false | Delete previous results and process again |
| `alternative` | bool | false | Store an additional result for the same image |
| `cyrillic` | bool | false | Also detect Cyrillic lines (latin profiles; see [Cyrillic detection](#cyrillic-detection)) |
| `merge_lines` | bool | true | Deprecated, ignored (nafrec always merges overlapping lines) |

Response (abridged):

```json
{
  "status": "success",
  "text": "Transcribed text here...",
  "confidence": 0.823,
  "hash": "a5c95bbd...",
  "doc_id": 12, "text_id": 31,
  "regions_detected": 2,
  "lines": [
    {
      "line_number": 1,
      "text": "First line of text",
      "confidence": 0.85,
      "detection_confidence": 0.93,
      "bbox": [0, 10, 500, 30],
      "orientation": null,
      "segment_id": "1",
      "script": null,
      "script_confidence": null
    }
  ],
  "model_version": "Kansallisarkisto/multicentury-htr-model",
  "model_details": {"engine": "nafrec", "nafrec_version": "0.4.0", "...": "..."},
  "detected_language_code": "fi",
  "processing_time_ms": 523
}
```

`confidence` is the mean text recognition confidence of the returned lines (`null` if no lines). `script` is set only when lines are classified (`cyrillic=true`, or a profile with both a latin and a Cyrillic model). `orientation` is always `null`: nafrec does not report line orientation.

### GET /languages

Lists the profiles: `code` (the `lang` value), `name`, `description`, `language` (stored in the database), `repo_id` (main recognition model), `recognizer`, `detector`, `cyrillic` (`none` / `optional` / `always`) and `cyrillic_model`.

### GET /health

Service status, database availability and the running engines (`engines_running`).

### Inference Modes

| Mode | RF-DETR confidence threshold |
|------|------------------------------|
| Fast | 0.18 |
| Balanced | 0.15 |
| Accurate | 0.12 |

With `"detector": "paddle"` the mode has no effect (Paddle uses its own thresholds, set in `nafrec_options`), and all modes of the profile share one engine.

---

## CLI Usage

```bash
python cli.py <image-or-folder> [--lang finnish] [--mode Balanced] [--cyrillic] [--device cuda]
             [--doc-type Historical_Manuscript] [--rerun] [--alternative]

# In Docker
docker compose --profile batch run --rm htr-cli
```

---

## Database Records

| db-core table / column | Source |
|------------------------|--------|
| `Pictures_Metadata.*` | Original image file (htr-core): size, dimensions, MIME type, filename, EXIF (make, model, DateTimeOriginal/DateTime, software, orientation, resolution), colour mode, bit depth, alpha, compression type, JPEG quality (estimated from the quantization tables), preprocessing info, raw EXIF |
| `Texts.original_raw_text`, `raw_text_sha256` | nafrec lines in reading order |
| `Texts.confidence_score` | Mean recognition confidence of the stored lines |
| `Texts.model_version` | Recognition model(s) nafrec actually used on the page |
| `Texts.model_details` | nafrec version, all models with types and descriptions, settings, page statistics (PC, PC25, PC50, PC75, N_LONG_ROWTEXT), nafrec's language, and per line: detection confidence, script, script confidence |
| `Texts.detected_language_code` | langdetect service; nafrec's language if the service gives nothing |
| `Text_Segments` | nafrec regions (RF-DETR, or the Paddle layout model): number (reading order), polygon, bbox, detection confidence (NULL for the full-page fallback region), line count |
| `Text_Lines` | nafrec lines: text, recognition confidence, polygon, bbox, parent segment. `orientation` is NULL |
| `Text_Language_Detections` | langdetect service (`detection_method` = fasttext) |
| `Processing_Status` | Completed, or Failed with `error_log` |

Lines without recognized text are not stored (their count is in `model_details.page.lines_without_text`).

---

## GPU Support

GPU support comes from nafrec and its ONNX Runtime extra:

- **NVIDIA CUDA** (`gpu`, `gpu-cu12`, `gpu-optimum`): recommended. `NAFREC_OPTIONS={"fp16_rec": true, "fp16_det": true}` reduces memory; `"enable_tensorrt": true` speeds up PP-OCR/Paddle models (engines are built on the first request and cached in `./trt_enginecache`).
- **AMD ROCm / MIGraphX** (`gpu-amd-rocm`, `gpu-amd-migraphx`): experimental in nafrec, requires a ROCm base image.
- **CPU** (`cpu`, `cpu-openvino`).
- DirectML and Apple MPS are not supported by nafrec; `ARCHXAI_DEVICE=directml` falls back to CPU.

Multiple GPUs are used automatically (one model worker each); restrict with `NAFREC_GPU_IDS`.

---

## Troubleshooting

| Symptom | Solution |
|---------|----------|
| First request is slow | Engine startup: models load in the nafrec workers. Later requests reuse the engine |
| Out of GPU memory | Lower `HTR_MAX_ENGINES`, use fp16 options, or use fewer language/mode combinations |
| `A model worker process died` | See the traceback above it in the `htr-api` log; the engine restarts on the next request |
| Language missing from `/languages` | The profile is invalid; see the error in the log |
| Workers fail to start in Docker | Increase `shm_size` in `docker-compose.yaml` |
| `ProxyError` / `Unable to connect to proxy` for `htr-api`, `data-retriever` etc. | The host's Docker client passes an HTTP proxy into the containers. Internal service names are exempted with `NO_PROXY` in `docker-compose.yaml`; add any other internal host to `NO_PROXY` in the shell before `docker compose up` |

```bash
docker compose logs -f htr-api
docker compose exec htr-api python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

---

## Project Structure

```
htr-core/
├── api.py                  # FastAPI server
├── cli.py                  # Command-line interface
├── languages.json          # Language profiles (models for nafrec)
├── download_models.py      # Pre-downloads the models at image build time
├── docker-compose.yaml / docker-compose.gpu.yaml / dockerfile
├── pyproject.toml
├── tests/                  # pytest (database tests need HTR_TEST_DB=1)
├── htr_core/
│   ├── service.py          # Pipeline orchestrator
│   ├── engine.py           # nafrec engines, options, nafrec page -> results
│   ├── model_resolver.py   # Hugging Face repo ids -> local model paths
│   ├── image_metadata.py   # Pictures_Metadata extraction
│   ├── visualization.py    # Boxed image
│   ├── database.py         # PostgreSQL (db-core) handler
│   ├── storage.py          # S3-compatible storage handler
│   ├── config.py           # Configuration, languages.json
│   ├── models.py           # Result models
│   └── exceptions.py
└── UI/                     # Gradio web interface
```

---

## License

MIT License

Copyright (c) 2026 ArchXAI project
