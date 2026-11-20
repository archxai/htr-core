# download_models.py
"""
Pre-download every model named in languages.json into the Hugging Face cache
(run at Docker build time so that the container works offline).

Standalone on purpose: it runs before htr-core and nafrec are installed.
Local paths in languages.json are skipped.
"""
import json
import os

from huggingface_hub import hf_hub_download, snapshot_download

MODEL_FIELDS = ("recognition_model", "processor", "cyrillic_recognition_model",
                "cyrillic_processor", "ppocr_model")
# Keep in sync with htr_core/config.py DEFAULT_SHARED_MODELS
DEFAULT_SHARED = {
    "detector": "rfdetr",
    "detection_model": "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl",
    "detection_model_file": "checkpoint_best_total.pth",
    "paddle_det_model": "PaddlePaddle/PP-OCRv6_medium_det_onnx",
    "paddle_det_model_file": None,
    "paddle_layout_model": "PaddlePaddle/PP-DocLayout_plus-L_onnx",
    "paddle_layout_model_file": None,
    "paddle_layout_labels_file": None,
    "script_classification_model": "Kansallisarkisto/cyrillic-latin-textline-classifier",
    "script_classification_model_file": None,
    "cyrillic_recognition_model": "Kansallisarkisto/cyrillic-large-handwritten",
}


def split(spec):
    if "@" in spec:
        repo, revision = spec.rsplit("@", 1)
        return repo, revision or None
    return spec, None


def fetch(spec, filename=None):
    if os.path.exists(spec):
        print(f"- {spec}: local path, skipped")
        return True
    repo, revision = split(spec)
    print(f"- downloading {repo}{'/' + filename if filename else ''} ...")
    try:
        if filename:
            hf_hub_download(repo_id=repo, filename=filename, revision=revision)
        else:
            snapshot_download(repo_id=repo, revision=revision)
        return True
    except Exception as e:
        print(f"  ✗ failed: {e}")
        return False


def collect_models(data):
    """{(model, filename or None)} for every model the language profiles use."""
    shared = dict(DEFAULT_SHARED)
    shared.update(data.get("_shared") or {})
    wanted = set()

    def setting(config, key):
        return config[key] if key in config else shared.get(key)

    for lang, config in data.items():
        if lang.startswith("_"):
            continue
        if isinstance(config, str):
            config = {"recognition_model": config}
        if "repo" in config:  # legacy format
            if config.get("backend") == "remote-onnx":
                continue
            config = dict(config, recognition_model=config["repo"])

        for field in MODEL_FIELDS:
            if config.get(field):
                wanted.add((config[field], None))

        detector = (config.get("detector") or (config.get("nafrec_options") or {}).get("detector")
                    or shared.get("detector") or "rfdetr")
        if detector == "paddle":
            options = config.get("nafrec_options") or {}
            if "paddle_det_model_path" not in options and setting(config, "paddle_det_model"):
                wanted.add((setting(config, "paddle_det_model"), setting(config, "paddle_det_model_file")))
            layout = setting(config, "paddle_layout_model")
            if "paddle_layout_model_path" not in options and layout:
                wanted.add((layout, setting(config, "paddle_layout_model_file")))
                labels = setting(config, "paddle_layout_labels_file")
                if labels and not os.path.exists(labels):
                    wanted.add((layout, labels))
        else:
            wanted.add((shared["detection_model"], shared.get("detection_model_file")))

        has_latin = config.get("recognition_model") or config.get("ppocr_model")
        # A latin profile + its own cyrillic model, or + the shared cyrillic model
        # when requests can turn cyrillic detection on (secondary_cyrillic, default on)
        optional_cyrillic = (has_latin and not config.get("cyrillic_recognition_model")
                             and config.get("secondary_cyrillic", True)
                             and shared.get("cyrillic_recognition_model"))
        if optional_cyrillic:
            wanted.add((shared["cyrillic_recognition_model"], None))
        if has_latin and (config.get("cyrillic_recognition_model") or optional_cyrillic):
            wanted.add((shared["script_classification_model"],
                        shared.get("script_classification_model_file")))
    return wanted


def main():
    lang_file = os.getenv("HTR_LANGUAGES_FILE", "languages.json")
    print(f"Loading languages from {lang_file}...")
    with open(lang_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    wanted = collect_models(data)
    failed = [spec for spec, filename in sorted(wanted, key=str) if not fetch(spec, filename)]
    if failed:
        # Not fatal: missing models are downloaded at runtime on first use
        print(f"WARNING: failed to download {failed}; they will be downloaded at runtime")


if __name__ == "__main__":
    main()
