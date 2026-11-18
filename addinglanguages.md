# Adding New Languages to ArchXAI HTR

Languages are profiles in `languages.json`. Each profile tells [nafrec](https://github.com/Kansallisarkisto-AI/nafrec) which recognition model(s) to use. Adding a language requires **no code changes**.

## File format

```json
{
  "_shared": {
    "detection_model": "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl",
    "detection_model_file": "checkpoint_best_total.pth",
    "script_classification_model": "Kansallisarkisto/cyrillic-latin-textline-classifier"
  },
  "finnish": {
    "description": "Finnish multi-century HTR",
    "recognition_model": "Kansallisarkisto/multicentury-htr-model"
  }
}
```

Keys starting with `_` are not languages. `_shared` holds the models used by every profile; the values above are the defaults.

Every model value is either a **Hugging Face repo id** (optionally pinned as `repo@revision`) or a **local path**. Models are downloaded into the image at build time (`download_models.py`) and resolved to local files before nafrec is started.

### Language fields

| Field | Description |
|-------|-------------|
| `description` | Shown in `/languages` |
| `recognition_model` | Latin-script TrOCR model (VisionEncoderDecoder) |
| `processor` | TrOCR processor, if not in the same repo as the model |
| `recognizer` | `trocr` (default) or `ppocr` |
| `ppocr_model` | PP-OCRv6 recognition model (repo, directory or `.onnx` file); used with `"recognizer": "ppocr"` instead of `recognition_model` |
| `ppocr_model_file`, `ppocr_char_dict_file` | File names inside `ppocr_model`, if the repo has several `.onnx` files or a non-default character dictionary |
| `cyrillic_recognition_model`, `cyrillic_processor` | Cyrillic-script TrOCR model (and processor) |
| `nafrec_options` | Any other nafrec option for this profile, names as in nafrec's [ARGS.md](https://github.com/Kansallisarkisto-AI/nafrec/blob/main/ARGS.md) without the dashes, e.g. `{"tile_size": 768, "detector": "paddle", ...}` |
| `db_language` | Value stored in `Texts.user_chosen_language` (max. 10 characters, db-core limit). Defaults to the profile key; required if the key is longer |

Model combinations (validated by nafrec at startup):

- **Latin only** (`recognition_model` or `ppocr_model`) or **cyrillic only** (`cyrillic_recognition_model`): every line goes to that model.
- **Latin and cyrillic**: every line is classified with the shared script classification model and sent to the matching recognizer. The script of each line is stored in `Texts.model_details`.

The inference mode of a request (`Fast` / `Balanced` / `Accurate`) sets nafrec's RF-DETR `confidence_threshold` (0.18 / 0.15 / 0.12) and overrides `nafrec_options`.

## Examples

```json
{
  "estonian_pp": {
    "description": "Estonian, PP-OCRv6 recognizer",
    "db_language": "et_ppocr",
    "recognizer": "ppocr",
    "ppocr_model": "Kansallisarkisto/estonian-ppocrv6-medium"
  },
  "fi_ru": {
    "description": "Mixed Finnish/Swedish and Russian documents",
    "recognition_model": "Kansallisarkisto/multicentury-htr-model",
    "cyrillic_recognition_model": "Kansallisarkisto/cyrillic-large-handwritten"
  },
  "my_language": {
    "description": "My custom handwritten text model",
    "recognition_model": "username/my-htr-model",
    "nafrec_options": {"tile_size": 768}
  }
}
```

### Migrating from the old format

The pre-nafrec `"repo"` / `"backend"` entries are still read: `repo` is used as `recognition_model` (with a warning in the log). Entries with `"backend": "remote-onnx"` are skipped: the separate cyrillic recognition service no longer exists; use `cyrillic_recognition_model` instead. ONNX TrOCR repos (e.g. `*-onnx`) only work if nafrec is installed with an optimum extra (`NAFREC_EXTRA=gpu-optimum`); otherwise use the PyTorch repos.

## Verification

```bash
docker compose build
docker compose up -d
curl http://localhost:8081/languages
```

Invalid profiles are skipped with an error message in the `htr-api` log. Model loading errors appear in the log on the first request to the profile.
