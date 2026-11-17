
# Adding New Languages to ArchXAI HTR

This guide explains how to extend the system's language support by modifying the `languages.json` configuration file. Adding a new language requires **zero code changes**.

## Model Requirements

### 1. Architecture: TrOCR (VisionEncoderDecoder)
All models must be based on the `microsoft/trocr-large-handwritten` architecture - a Vision Transformer encoder with a language model decoder.

### 2. Hosting: Hugging Face Hub
The model must be hosted on [Hugging Face](https://huggingface.co/models). Provide the `repo_id` (e.g., `Kansallisarkisto/estonian-large-handwritten`).

### 3. Input Dimensions
The system processes text-line images resized to 192px height × 1024px width. Standard TrOCR models handle this automatically.

---

## How to Add a Language

1. **Find a Model**: Locate a TrOCR-based handwritten text recognition model on Hugging Face
2. **Open `languages.json`**: Edit the configuration file in the project root
3. **Choose Backend Type**: Select the appropriate backend for your model

### Backend Types

| Backend | Description | When to Use |
|---------|-------------|-------------|
| `local-pytorch` | PyTorch model, runs in main API | Default, most models |
| `local-onnx` | ONNX model, GPU optimized | Faster inference on GPU |
| `remote-onnx` | External API service | Separate microservice (e.g., Cyrillic) |

### Language Entry Format

```json
"language_name": {
    "repo": "huggingface-user/model-repo-id",
    "description": "Brief description of the model",
    "backend": "local-pytorch"
}
```

### Example: Adding a New Language

```json
{
  "estonian": {
    "repo": "Kansallisarkisto/estonian-large-handwritten",
    "description": "Estonian 19th-century manuscripts",
    "backend": "local-pytorch"
  },
  "finnish": {
    "repo": "Kansallisarkisto/multicentury-htr-model-onnx",
    "description": "Finnish multi-century HTR",
    "backend": "local-onnx"
  },
  "my_language": {
    "repo": "username/my-htr-model",
    "description": "My custom handwritten text model",
    "backend": "local-pytorch"
  }
}
```

### Remote Backend (External Service)

For models running in a separate microservice:

```json
"russian": {
    "repo": "Kansallisarkisto/cyrillic-large-handwritten-onnx",
    "description": "Historical Russian Cyrillic handwriting",
    "backend": "remote-onnx",
    "endpoint": "http://cyrillic-recognition-api:8091",
    "timeout": 180
}
```

---

## Verification

After saving `languages.json`, rebuild and restart the service:

```bash
docker compose build
docker compose up -d
```

Check the `/languages` endpoint:
```bash
curl http://localhost:8081/languages
```

---

## Troubleshooting

| Symptom | Solution |
|---------|----------|
| Model not loading | Verify the `repo` exists on Hugging Face and is public |
| Wrong backend error | Ensure `backend` is one of: `local-pytorch`, `local-onnx`, `remote-onnx` |
| Remote service timeout | Increase `timeout` value or check the external service is running |
| Poor recognition | Try a `large` variant of TrOCR or a model trained on similar handwriting |