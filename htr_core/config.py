# htr_core/config.py
"""
Configuration for htr-core.

All inference is done by nafrec (https://github.com/Kansallisarkisto-AI/nafrec).
This module only describes *which* models nafrec should use for each language
profile and how the htr-core inference modes map to nafrec options.

languages.json format
---------------------
Keys starting with "_" are not languages. "_shared" holds the models that are
shared by all languages:

    {
      "_shared": {
        "detector": "rfdetr",
        "detection_model": "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl",
        "detection_model_file": "checkpoint_best_total.pth",
        "script_classification_model": "Kansallisarkisto/cyrillic-latin-textline-classifier"
      },
      "finnish": {
        "description": "...",
        "recognition_model": "Kansallisarkisto/multicentury-htr-model"
      },
      "russian": {
        "cyrillic_recognition_model": "Kansallisarkisto/cyrillic-large-handwritten"
      }
    }

Every model value is either a Hugging Face repo id or a local path. See
addinglanguages.md for all supported fields.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("htr_core.config")

# =============================================================================
# Inference modes
# =============================================================================

# htr-core inference mode -> RF-DETR detection confidence threshold
# (nafrec option `confidence_threshold`). These are the values htr-core used
# before nafrec; nafrec's own default (0.15) equals "Balanced".
MODE_CONFIDENCE_THRESHOLDS: Dict[str, float] = {
    "Fast": 0.18,
    "Balanced": 0.15,
    "Accurate": 0.12,
}
INFERENCE_MODES = tuple(MODE_CONFIDENCE_THRESHOLDS)

# Texts.user_chosen_language is VARCHAR(10) in db-core.
DB_LANGUAGE_MAX_LENGTH = 10

# =============================================================================
# Shared models (defaults; can be overridden in languages.json "_shared")
# =============================================================================

DEFAULT_SHARED_MODELS: Dict[str, Any] = {
    # Detector used by languages that don't set "detector": "rfdetr" or "paddle"
    "detector": "rfdetr",
    # RF-DETR: text regions and lines from one model
    "detection_model": "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl",
    "detection_model_file": "checkpoint_best_total.pth",
    # Paddle: DB text line detection model + optional PP-DocLayout layout model
    # (regions). Without a layout model the whole page is one region.
    # *_file = None: the only .onnx file in the repo / directory.
    "paddle_det_model": "PaddlePaddle/PP-OCRv6_medium_det_onnx",
    "paddle_det_model_file": None,
    "paddle_layout_model": "PaddlePaddle/PP-DocLayout_plus-L_onnx",
    "paddle_layout_model_file": None,
    # Class names of the layout model, one per line (None: nafrec's built-in
    # PP-DocLayout_plus-L classes). A file in paddle_layout_model, or a path.
    "paddle_layout_labels_file": None,
    "script_classification_model": "Kansallisarkisto/cyrillic-latin-textline-classifier",
    "script_classification_model_file": None,  # None = the only .pt/.pth file in the repo
    # Cyrillic TrOCR model added to a latin profile when a request asks for
    # Cyrillic detection (cyrillic=true); lines are then routed by script.
    "cyrillic_recognition_model": "Kansallisarkisto/cyrillic-large-handwritten",
    "cyrillic_processor": None,  # None = same repo as the model
}

# Values of a profile's Cyrillic support (see cyrillic_support())
CYRILLIC_NONE, CYRILLIC_OPTIONAL, CYRILLIC_ALWAYS = "none", "optional", "always"

DETECTORS = ("rfdetr", "paddle")

# Detection fields a language may override (for detector "paddle")
LANGUAGE_DETECTION_FIELDS = (
    "paddle_det_model", "paddle_det_model_file",
    "paddle_layout_model", "paddle_layout_model_file", "paddle_layout_labels_file",
)

# =============================================================================
# Runtime settings
# =============================================================================

LANGUAGES_FILE = os.getenv(
    "HTR_LANGUAGES_FILE",
    str(Path(__file__).parent.parent / "languages.json"),
)

# Max. number of nafrec engines (language + mode combinations) kept running at
# once. Every engine holds its own copy of all its models on every device.
MAX_ENGINES = max(1, int(os.getenv("HTR_MAX_ENGINES", "2")))

# Where images are written for nafrec (it reads its input images from disk).
TMP_DIR = os.getenv("HTR_TMP_DIR") or None


def _json_env(name: str) -> Dict[str, Any]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"{name} is not valid JSON: {e}") from e
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def global_nafrec_options() -> Dict[str, Any]:
    """
    nafrec options shared by all engines, from the environment.

    ARCHXAI_DEVICE        cpu | cuda | cuda:N   (default: cuda if available, else cpu)
    NAFREC_GPU_IDS        e.g. "0,1"            (default: all visible GPUs)
    NAFREC_CPU_PROCESSES                        (default: nafrec's automatic value)
    NAFREC_OPTIONS        JSON object with any other nafrec option,
                          e.g. {"fp16_rec": true, "tile_size": 768}
    """
    options: Dict[str, Any] = {}

    device = os.getenv("ARCHXAI_DEVICE", "").strip().lower()
    if device:
        if device in ("rocm", "hip"):
            # ROCm builds of PyTorch expose the CUDA API
            device = "cuda"
        if device in ("directml", "dml", "mps"):
            logger.warning("ARCHXAI_DEVICE=%s is not supported by nafrec; using cpu", device)
            device = "cpu"
        if device.startswith("cuda:"):
            options["gpu_ids"] = [int(device.split(":", 1)[1])]
            device = "cuda"
        if device not in ("cuda", "cpu"):
            raise ValueError(f"Unsupported ARCHXAI_DEVICE={device!r} (use cpu, cuda or cuda:N)")
        options["device"] = device

    gpu_ids = os.getenv("NAFREC_GPU_IDS", "").strip()
    if gpu_ids:
        options["gpu_ids"] = [int(x) for x in gpu_ids.replace(" ", ",").split(",") if x]

    cpu_processes = os.getenv("NAFREC_CPU_PROCESSES", "").strip()
    if cpu_processes:
        options["cpu_processes"] = int(cpu_processes)

    options.update(_json_env("NAFREC_OPTIONS"))
    return options


# =============================================================================
# Language configuration
# =============================================================================

LANGUAGE_MAP: Dict[str, Dict[str, Any]] = {}
SHARED_MODELS: Dict[str, Any] = dict(DEFAULT_SHARED_MODELS)


def _normalize_language(lang: str, config: Any) -> Optional[Dict[str, Any]]:
    """Validate one languages.json entry and return its normalized form (None = skip)."""
    if isinstance(config, str):
        # Legacy simple format {"language": "repo"} -> latin TrOCR model
        config = {"recognition_model": config}
    if not isinstance(config, dict):
        logger.error("languages.json: entry %r is not an object, skipped", lang)
        return None

    config = dict(config)

    # Legacy format (pre-nafrec): {"repo": ..., "backend": ...}
    if "repo" in config:
        backend = config.pop("backend", "local-pytorch")
        repo = config.pop("repo")
        for legacy_key in ("endpoint", "timeout", "onnx"):
            config.pop(legacy_key, None)
        if backend == "remote-onnx":
            logger.error(
                "languages.json: %r uses the removed 'remote-onnx' backend. Recognition now runs "
                "in nafrec; configure 'recognition_model' and/or 'cyrillic_recognition_model' "
                "instead (see addinglanguages.md). Skipped.", lang)
            return None
        logger.warning(
            "languages.json: %r uses the legacy 'repo'/'backend' format; treating %r as "
            "'recognition_model'. Please update the entry (see addinglanguages.md).", lang, repo)
        config.setdefault("recognition_model", repo)

    detector = config.get("detector")
    if detector is not None and detector not in DETECTORS:
        logger.error("languages.json: %r has unknown detector %r (use %s), skipped",
                     lang, detector, " or ".join(DETECTORS))
        return None
    nafrec_detector = (config.get("nafrec_options") or {}).get("detector")
    if nafrec_detector is not None and nafrec_detector not in DETECTORS:
        logger.error("languages.json: %r: nafrec_options.detector %r is not supported by htr-core "
                     "(use %s), skipped", lang, nafrec_detector, " or ".join(DETECTORS))
        return None

    recognizer = config.get("recognizer", "trocr")
    if recognizer not in ("trocr", "ppocr"):
        logger.error("languages.json: %r has unknown recognizer %r, skipped", lang, recognizer)
        return None
    config["recognizer"] = recognizer

    latin_model = config.get("ppocr_model") if recognizer == "ppocr" else config.get("recognition_model")
    if not (latin_model or config.get("cyrillic_recognition_model")):
        logger.error(
            "languages.json: %r has no recognition model (set 'recognition_model', "
            "'ppocr_model' with \"recognizer\": \"ppocr\", or 'cyrillic_recognition_model'), skipped",
            lang)
        return None

    # Cyrillic as a per-request option ("secondary_cyrillic"): allowed by
    # default for profiles with only a latin model.
    has_own_cyrillic = bool(config.get("cyrillic_recognition_model"))
    if config.get("secondary_cyrillic") and has_own_cyrillic:
        logger.warning("languages.json: %r already has a cyrillic_recognition_model; "
                       "'secondary_cyrillic' is ignored", lang)
    config["secondary_cyrillic"] = bool(
        config.get("secondary_cyrillic", True) and latin_model and not has_own_cyrillic)
    config.setdefault("name", lang.replace("_", " ").capitalize())

    db_language = config.get("db_language") or lang
    if len(db_language) > DB_LANGUAGE_MAX_LENGTH:
        logger.error(
            "languages.json: %r is longer than %d characters, which db-core can't store in "
            "Texts.user_chosen_language. Add a shorter \"db_language\" to the entry. Skipped.",
            db_language, DB_LANGUAGE_MAX_LENGTH)
        return None
    config["db_language"] = db_language

    options = config.get("nafrec_options") or {}
    if not isinstance(options, dict):
        logger.error("languages.json: %r 'nafrec_options' must be an object, skipped", lang)
        return None
    config["nafrec_options"] = options
    config.setdefault("description", None)
    return config


def _load_languages() -> Dict[str, Dict[str, Any]]:
    """
    (Re)load languages.json into LANGUAGE_MAP and SHARED_MODELS.
    Returns the normalized language map {language_key: config}.
    """
    try:
        with open(LANGUAGES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        logger.warning("Languages file not found: %s", LANGUAGES_FILE)
        data = {}
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON in languages file %s: %s", LANGUAGES_FILE, e)
        data = {}

    shared = dict(DEFAULT_SHARED_MODELS)
    shared.update(data.get("_shared") or {})
    if shared.get("detector") not in DETECTORS:
        logger.error("languages.json: _shared.detector %r is not supported, using rfdetr",
                     shared.get("detector"))
        shared["detector"] = "rfdetr"

    normalized: Dict[str, Dict[str, Any]] = {}
    for lang, config in data.items():
        if lang.startswith("_"):
            continue
        entry = _normalize_language(lang.lower(), config)
        if entry is not None:
            normalized[lang.lower()] = entry

    # Update in place so that `from .config import LANGUAGE_MAP` stays valid
    LANGUAGE_MAP.clear()
    LANGUAGE_MAP.update(normalized)
    SHARED_MODELS.clear()
    SHARED_MODELS.update(shared)

    logger.info("Loaded %d language configurations from %s", len(LANGUAGE_MAP), LANGUAGES_FILE)
    return LANGUAGE_MAP


def get_language_config(language: str) -> Dict[str, Any]:
    """Return the normalized configuration of a language (ValueError if unknown)."""
    if not LANGUAGE_MAP:
        _load_languages()
    lang_lower = language.lower()
    if lang_lower not in LANGUAGE_MAP:
        available = ", ".join(sorted(LANGUAGE_MAP)) or "none"
        raise ValueError(f"Language '{language}' not found. Available languages: {available}")
    return LANGUAGE_MAP[lang_lower]


def detector_for(config: Dict[str, Any]) -> str:
    """
    Detector of a language: its "detector", else nafrec_options.detector, else
    the "detector" in NAFREC_OPTIONS, else _shared.detector.
    """
    return (config.get("detector")
            or (config.get("nafrec_options") or {}).get("detector")
            or global_nafrec_options().get("detector")
            or SHARED_MODELS.get("detector")
            or "rfdetr")


def detection_setting(config: Dict[str, Any], key: str) -> Any:
    """A detection model setting: the language's own value if it has the key, else _shared."""
    return config[key] if key in config else SHARED_MODELS.get(key)


def engine_mode(language: str, mode: str) -> str:
    """
    The inference mode an engine is started with. The modes only change the
    RF-DETR confidence threshold, so with the Paddle detector all modes would
    be identical engines: they share one ("Balanced") instead of loading the
    same models up to three times.
    """
    if detector_for(get_language_config(language)) == "paddle":
        return "Balanced"
    return mode


def cyrillic_support(config: Dict[str, Any]) -> str:
    """
    "always":   the profile has its own cyrillic model (cyrillic only, or a fixed
                latin + cyrillic combination with script classification)
    "optional": latin profile; a request can add the shared cyrillic model and
                script classification (cyrillic=true)
    "none":     neither
    """
    if config.get("cyrillic_recognition_model"):
        return CYRILLIC_ALWAYS
    if config.get("secondary_cyrillic") and SHARED_MODELS.get("cyrillic_recognition_model"):
        return CYRILLIC_OPTIONAL
    return CYRILLIC_NONE


def primary_model(config: Dict[str, Any]) -> Optional[str]:
    """The main recognition model of a language (for listings)."""
    if config.get("recognizer") == "ppocr" and config.get("ppocr_model"):
        return config["ppocr_model"]
    return config.get("recognition_model") or config.get("cyrillic_recognition_model")


def get_repo_for_language(language: str) -> str:
    """Kept for backwards compatibility: the main recognition model of a language."""
    return primary_model(get_language_config(language)) or ""


# Initialize language map on module load
_load_languages()
