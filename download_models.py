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
DEFAULT_SHARED = {
    "detection_model": "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl",
    "detection_model_file": "checkpoint_best_total.pth",
    "script_classification_model": "Kansallisarkisto/cyrillic-latin-textline-classifier",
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


def main():
    lang_file = os.getenv("HTR_LANGUAGES_FILE", "languages.json")
    print(f"Loading languages from {lang_file}...")
    with open(lang_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    shared = dict(DEFAULT_SHARED)
    shared.update(data.get("_shared") or {})
    wanted = {(shared["detection_model"], shared.get("detection_model_file"))}

    needs_classifier = False
    for lang, config in data.items():
        if lang.startswith("_"):
            continue
        if isinstance(config, str):
            config = {"recognition_model": config}
        has_latin = False
        for field in MODEL_FIELDS:
            if config.get(field):
                wanted.add((config[field], None))
        if config.get("recognition_model") or config.get("ppocr_model"):
            has_latin = True
        if has_latin and config.get("cyrillic_recognition_model"):
            needs_classifier = True

    if needs_classifier:
        wanted.add((shared["script_classification_model"],
                    shared.get("script_classification_model_file")))

    failed = [spec for spec, filename in sorted(wanted, key=str) if not fetch(spec, filename)]
    if failed:
        # Not fatal: missing models are downloaded at runtime on first use
        print(f"WARNING: failed to download {failed}; they will be downloaded at runtime")


if __name__ == "__main__":
    main()
