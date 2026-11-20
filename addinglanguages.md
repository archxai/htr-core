# Adding New Languages to ArchXAI HTR

Languages are profiles in `languages.json`. Each profile tells [nafrec](https://github.com/Kansallisarkisto-AI/nafrec) which recognition model(s) to use. Adding a language requires **no code changes**.

## File format

```json
{
  "_shared": {
    "detector": "rfdetr",
    "detection_model": "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl",
    "detection_model_file": "checkpoint_best_total.pth",
    "paddle_det_model": "PaddlePaddle/PP-OCRv6_medium_det_onnx",
    "paddle_layout_model": "PaddlePaddle/PP-DocLayout_plus-L_onnx",
    "script_classification_model": "Kansallisarkisto/cyrillic-latin-textline-classifier",
    "cyrillic_recognition_model": "Kansallisarkisto/cyrillic-large-handwritten"
  },
  "finnish": {
    "name": "Finnish (TrOCR)",
    "description": "Finnish multi-century handwriting. TrOCR model, RF-DETR detection.",
    "recognition_model": "Kansallisarkisto/multicentury-htr-model"
  },
  "finnish_ppocr": {
    "name": "Finnish (PP-OCRv6)",
    "description": "Finnish handwritten and typewritten text. PP-OCRv6 model, Paddle detection.",
    "db_language": "finnish",
    "recognizer": "ppocr",
    "ppocr_model": "Kansallisarkisto/multicentury-ppocrv6-medium",
    "detector": "paddle"
  }
}
```

Keys starting with `_` are not languages. `_shared` holds the models used by every profile; the values above are the defaults. `_shared.detector` is the detector of every profile that doesn't set its own (see [Detectors](#detectors)).

Every model value is either a **Hugging Face repo id** (optionally pinned as `repo@revision`) or a **local path**. Models are downloaded into the image at build time (`download_models.py`) and resolved to local files before nafrec is started.

### Language fields

| Field | Description |
|-------|-------------|
| `name` | Display name in the UI and `/languages` (default: the key, capitalized) |
| `description` | Shown with the name in the UI's model selector and in `/languages` |
| `recognition_model` | Latin-script TrOCR model (VisionEncoderDecoder) |
| `processor` | TrOCR processor, if not in the same repo as the model |
| `recognizer` | `trocr` (default) or `ppocr` |
| `ppocr_model` | PP-OCRv6 recognition model (repo, directory or `.onnx` file); used with `"recognizer": "ppocr"` instead of `recognition_model` |
| `ppocr_model_file`, `ppocr_char_dict_file` | File names inside `ppocr_model`, if the repo has several `.onnx` files or a non-default character dictionary |
| `cyrillic_recognition_model`, `cyrillic_processor` | Cyrillic-script TrOCR model (and processor) |
| `detector` | `rfdetr` or `paddle`, overrides `_shared.detector` |
| `paddle_det_model`, `paddle_layout_model`, ... | Paddle models for this profile, overriding `_shared` (see [Detectors](#detectors)) |
| `nafrec_options` | Any other nafrec option for this profile, names as in nafrec's [ARGS.md](https://github.com/Kansallisarkisto-AI/nafrec/blob/main/ARGS.md) without the dashes, e.g. `{"tile_size": 768, "detector": "paddle", ...}` |
| `db_language` | The language stored in `Texts.user_chosen_language` (max. 10 characters, db-core limit), e.g. `finnish` for a `finnish_ppocr` profile. Defaults to the profile key; required if the key is longer |
| `secondary_cyrillic` | `true` (default) / `false`: whether requests may add Cyrillic detection to this latin profile (`cyrillic=true`) |

Model combinations (validated by nafrec at startup):

- **Latin only** (`recognition_model` or `ppocr_model`) or **cyrillic only** (`cyrillic_recognition_model`): every line goes to that model.
- **Latin and cyrillic**: every line is classified with the shared script classification model and sent to the matching recognizer. The script of each line is stored in `Texts.model_details`.
- **Latin, Cyrillic on request** (default for latin profiles): a request with `cyrillic=true` adds `_shared.cyrillic_recognition_model` (default `Kansallisarkisto/cyrillic-large-handwritten`) and script classification. This avoids a separate profile for every latin + Cyrillic combination. Set `"secondary_cyrillic": false` to disallow it for a profile.

The inference mode of a request (`Fast` / `Balanced` / `Accurate`) sets nafrec's RF-DETR `confidence_threshold` (0.18 / 0.15 / 0.12) and overrides `nafrec_options`.

## Detectors

Text regions and lines are detected with one of two nafrec backends:

**`rfdetr`** (default): one RF-DETR segmentation model finds both regions and lines (`detection_model`, `detection_model_file`). The inference mode sets its confidence threshold.

**`paddle`**: two ONNX models.

| Setting | Default | Description |
|---------|---------|-------------|
| `paddle_det_model` | `PaddlePaddle/PP-OCRv6_medium_det_onnx` | DB text line detection model (required) |
| `paddle_det_model_file` | the only `.onnx` file | File inside `paddle_det_model` |
| `paddle_layout_model` | `PaddlePaddle/PP-DocLayout_plus-L_onnx` | PP-DocLayout layout model for the text regions. `null`: no layout model, the whole page is one region |
| `paddle_layout_model_file` | the only `.onnx` file | File inside `paddle_layout_model` |
| `paddle_layout_labels_file` | built-in PP-DocLayout_plus-L classes | Class names of the layout model, one per line (a file in `paddle_layout_model`, or a path). Needed for other PP-DocLayout variants |

These can be set in `_shared` or per profile. Thresholds and pre/postprocessing go in `nafrec_options`, e.g. `paddle_det_box_thresh`, `paddle_layout_threshold`, `paddle_layout_ignore_classes` (layout classes to drop, together with the text lines inside them), `paddle_layout_mean` / `paddle_layout_std` (PicoDet-based S/M layout models use `[0.229, 0.224, 0.225]` as std), `enable_tensorrt`. See nafrec's [ARGS.md](https://github.com/Kansallisarkisto-AI/nafrec/blob/main/ARGS.md). Model paths given directly in `nafrec_options` (`paddle_det_model_path`, `paddle_layout_model_path`, `paddle_layout_labels_path`) take precedence.

With `paddle` the inference mode has no effect (the modes only change the RF-DETR threshold), so all modes of a Paddle profile share one engine. The layout class of each region is not passed on by nafrec, so regions are stored with category `text_region` as with RF-DETR. nafrec notes that the Paddle models are untested on AMD GPUs.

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
  "fi_paddle": {
    "description": "Finnish/Swedish, Paddle detection",
    "detector": "paddle",
    "recognition_model": "Kansallisarkisto/multicentury-htr-model",
    "nafrec_options": {"paddle_layout_ignore_classes": ["image", "chart", "seal"]}
  },
  "et_lines": {
    "description": "Estonian, Paddle line detection only (whole page as one region)",
    "detector": "paddle",
    "paddle_layout_model": null,
    "recognizer": "ppocr",
    "ppocr_model": "Kansallisarkisto/estonian-ppocrv6-medium"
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
