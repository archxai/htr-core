"""
Configuration module for HTR Core.
Loads language definitions from JSON and validates HuggingFace repos.
"""
import json
import logging
import os
import threading
from pathlib import Path
from typing import Dict, Tuple, Optional, Any

logger = logging.getLogger("htr_core.config")

# =============================================================================
# SEGMENTATION THRESHOLDS (Demo-matching)
# =============================================================================

SEGMENTATION_MAX_SIZE = 768
SEGMENTATION_CONFIDENCE_THRESHOLD = 0.15
SEGMENTATION_LINE_PERCENTAGE_THRESHOLD = 7e-05  # 0.007% of image
SEGMENTATION_REGION_PERCENTAGE_THRESHOLD = 7e-05
SEGMENTATION_LINE_IOU = 0.3
SEGMENTATION_REGION_IOU = 0.3
SEGMENTATION_LINE_OVERLAP_THRESHOLD = 0.5
SEGMENTATION_REGION_OVERLAP_THRESHOLD = 0.5

# Class IDs for segmentation model
SEGMENTATION_CLASS_ID_REGION = 1
SEGMENTATION_CLASS_ID_LINE = 2

# =============================================================================
# RECOGNITION SETTINGS
# =============================================================================

RECOGNITION_BATCH_SIZE = 10
RECOGNITION_IMG_HEIGHT = 192
RECOGNITION_IMG_WIDTH = 1024
RECOGNITION_MAX_LENGTH = 128

# =============================================================================
# IMAGE ENHANCEMENT (External API Only)
# =============================================================================

# Confidence threshold for triggering enhancement retry
CONFIDENCE_RETRY_THRESHOLD = 0.15

# External image-enhance microservice endpoints
IMAGE_ENHANCE_URL = os.getenv("IMAGE_ENHANCE_URL", "http://image-enhance-archxai/enhance")
IMAGE_ENHANCE_URL_ALL = os.getenv("IMAGE_ENHANCE_URL_ALL", "http://image-enhance-archxai/enhance/all")
IMAGE_ENHANCE_TIMEOUT = float(os.getenv("IMAGE_ENHANCE_TIMEOUT", "10.0"))

# Default detection model (used by all languages)
DEFAULT_DETECTION_REPO_ID = "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl"
DEFAULT_DETECTION_FILENAME = "checkpoint_best_total.pth"


# =============================================================================
# CPU/THREADING CONFIGURATION
# =============================================================================

# Number of threads for PyTorch (0 = auto-detect)
HTR_THREADS = int(os.getenv("HTR_THREADS", min(32, os.cpu_count() or 8)))

# Number of threads for ONNX Runtime
ONNX_THREADS = int(os.getenv("ONNX_THREADS", min(16, os.cpu_count() or 4)))

# Number of threads for OpenCV
CV2_THREADS = int(os.getenv("CV2_THREADS", min(16, os.cpu_count() or 4)))

# Batch size for parallel line recognition
HTR_BATCH_SIZE = int(os.getenv("HTR_BATCH_SIZE", "8"))

# Enable parallel line processing
HTR_PARALLEL_LINES = os.getenv("HTR_PARALLEL_LINES", "true").lower() == "true"

# Minimum lines to trigger parallel processing
HTR_PARALLEL_THRESHOLD = int(os.getenv("HTR_PARALLEL_THRESHOLD", "4"))

# =============================================================================
# PREPROCESSING CONFIGURATION (External API)
# =============================================================================

PREPROCESSING_ENABLED = os.getenv("PREPROCESSING_ENABLED", "true").lower() == "true"
PREPROCESS_URL = os.getenv("PREPROCESS_URL", "http://image-enhance-archxai/preprocess")
PREPROCESS_TIMEOUT = float(os.getenv("PREPROCESS_TIMEOUT", "30.0"))
PREPROCESSING_METHOD = os.getenv("PREPROCESSING_METHOD", "denoise")  # denoise, denoise_strong, stretch, none

# Debug mode
DEBUG_MODE = os.getenv("DEBUG_LOGS", "false").lower() == "true"

# =============================================================================
# CACHE CONFIGURATION
# =============================================================================

LANGUAGES_FILE = os.getenv("HTR_LANGUAGES_FILE", "languages.json")
CACHE_DIR = Path(os.getenv("HTR_CACHE_DIR", ".htr_cache"))
VALIDATION_CACHE_FILE = CACHE_DIR / "validation_cache.json"

# Thread-safe lock for cache operations
_CACHE_LOCK = threading.Lock()
_VALIDATION_CACHE: Optional[Dict[str, Dict[str, Any]]] = None

# =============================================================================
# DEFAULT LANGUAGE REPOS
# =============================================================================

DEFAULT_LANGUAGE_REPOS: Dict[str, str] = {
    "estonian": "Kansallisarkisto/estonian-large-handwritten",
    "finnish": "Kansallisarkisto/multicentury-htr-model",
    "swedish": "Kansallisarkisto/multicentury-htr-model",
    "latvian": "Kansallisarkisto/latvian-large-handwritten",
}

# Global caches (populated at runtime)
_LANGUAGE_MAP: Optional[Dict[str, Dict[str, Any]]] = None
_LANGUAGE_REPO_MAP: Optional[Dict[str, str]] = None


# =============================================================================
# CACHE FUNCTIONS
# =============================================================================

def _ensure_cache_dir() -> Path:
    """Ensure the cache directory exists."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return CACHE_DIR
    except Exception as e:
        logger.warning(f"Could not create cache directory '{CACHE_DIR}': {e}")
        return Path(".")


def _load_validation_cache() -> Dict[str, Dict[str, Any]]:
    """Load the validation cache from disk (thread-safe)."""
    global _VALIDATION_CACHE
    with _CACHE_LOCK:
        if _VALIDATION_CACHE is not None:
            return _VALIDATION_CACHE
        
        cache_path = VALIDATION_CACHE_FILE
        _VALIDATION_CACHE = {}
        
        if cache_path.exists():
            try:
                with cache_path.open("r", encoding="utf-8") as f:
                    loaded_cache = json.load(f)
                    if isinstance(loaded_cache, dict):
                        _VALIDATION_CACHE = loaded_cache
                        logger.info(f"Loaded validation cache from '{cache_path}' ({len(_VALIDATION_CACHE)} entries)")
                    else:
                        logger.warning(f"Invalid cache schema at '{cache_path}' - resetting")
                        _VALIDATION_CACHE = {}
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Could not load validation cache from '{cache_path}': {e}")
                _VALIDATION_CACHE = {}
        else:
            logger.info(f"No validation cache found at '{cache_path}' - starting fresh")
        
        return _VALIDATION_CACHE


def _save_validation_cache() -> None:
    """Save the validation cache to disk (thread-safe)."""
    global _VALIDATION_CACHE
    with _CACHE_LOCK:
        if _VALIDATION_CACHE is None:
            return
        
        cache_path = VALIDATION_CACHE_FILE
        try:
            _ensure_cache_dir()
            with cache_path.open("w", encoding="utf-8") as f:
                json.dump(_VALIDATION_CACHE, f, indent=2, ensure_ascii=False)
        except IOError as e:
            logger.warning(f"Could not save validation cache to '{cache_path}': {e}")


def _validate_repo_metadata(repo_id: str) -> Dict[str, Any]:
    """
    Validate Hugging Face repo and return metadata.
    Uses cache to avoid redundant HF API calls.
    """
    cache = _load_validation_cache()
    
    if repo_id in cache:
        entry = cache[repo_id]
        if entry.get("valid"):
            return entry
    
    try:
        from huggingface_hub import model_info
        info = model_info(repo_id)
        
        # Check for ONNX files
        onnx_files = [f.rfilename for f in info.siblings if f.rfilename.endswith(".onnx")]
        has_onnx = len(onnx_files) > 0
        
        # Check for PyTorch files
        pt_files = [f.rfilename for f in info.siblings if f.rfilename.endswith(".bin") or f.rfilename.endswith(".safetensors")]
        has_pytorch = len(pt_files) > 0
        
        entry = {
            "valid": True,
            "model_type": info.modelId,
            "tags": info.tags,
            "has_onnx": has_onnx,
            "has_pytorch": has_pytorch,
            "files": [f.rfilename for f in info.siblings]
        }
        
        # Update cache
        cache[repo_id] = entry
        _save_validation_cache()
        
        logger.info(f"✓ Validated repo '{repo_id}' - ONNX: {has_onnx}, PyTorch: {has_pytorch}")
        return entry
        
    except Exception as e:
        logger.warning(f"Invalid Hugging Face repo for language '{repo_id}': {e}")
        
        entry = {"valid": False, "error": str(e)}
        cache[repo_id] = entry
        _save_validation_cache()
        
        return entry


def clear_validation_cache() -> int:
    """Clear the validation cache and return number of entries removed."""
    global _VALIDATION_CACHE
    with _CACHE_LOCK:
        count = len(_VALIDATION_CACHE) if _VALIDATION_CACHE else 0
        _VALIDATION_CACHE = {}
        
        if VALIDATION_CACHE_FILE.exists():
            try:
                VALIDATION_CACHE_FILE.unlink()
                logger.info(f"Cleared validation cache file")
            except Exception as e:
                logger.warning(f"Could not clear cache file: {e}")
        
        return count


# =============================================================================
# LANGUAGE LOADING
# =============================================================================

def load_custom_languages(path: str = LANGUAGES_FILE) -> Dict[str, Dict[str, Any]]:
    """
    Load language mappings from a JSON file.
    
    File format:
    {
        "estonian": {
            "repo": "Kansallisarkisto/estonian-large-handwritten",
            "description": "Estonian 19th-century manuscripts",
            "onnx": false
        }
    }
    
    Returns: Dict[language_name, {repo, description, onnx}]
    """
    custom_langs: Dict[str, Dict[str, Any]] = {}
    file_path = Path(path)
    
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required configuration file not found: '{path}'. "
            f"Please create 'languages.json' in your project root with language definitions. "
            f"See htr-core README for format."
        )
    
    logger.info(f"Loading custom languages from '{file_path}'...")
    
    try:
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not isinstance(data, dict):
            raise ValueError(
                f"Expected JSON object at '{path}', got {type(data).__name__}. "
                "Expected format: {\"language_name\": {\"repo\": \"repo_id\", \"description\": \"...\"}}"
            )
        
        for lang_name, repo_spec in data.items():
            if isinstance(repo_spec, str):
                # Simple format: "repo_id"
                custom_langs[lang_name] = {
                    "repo": repo_spec,
                    "description": None,
                    "onnx": False
                }
            elif isinstance(repo_spec, dict):
                custom_langs[lang_name] = {
                    "repo": repo_spec.get("repo", ""),
                    "description": repo_spec.get("description"),
                    "onnx": repo_spec.get("onnx", False)
                }
            else:
                logger.warning(f"Invalid spec for language '{lang_name}', skipping")
        
        logger.info(f"Loaded {len(custom_langs)} languages from '{path}'")
        return custom_langs
    
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in '{path}': {e}")


def _build_language_maps() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """
    Build both language maps:
    1. Full config map (dict values) - for API responses
    2. Repo-only map (string values) - for HTR processor
    
    Returns: (full_config_map, repo_only_map)
    """
    global _LANGUAGE_MAP, _LANGUAGE_REPO_MAP
    
    # Start with defaults
    full_map: Dict[str, Dict[str, Any]] = {}
    repo_map: Dict[str, str] = DEFAULT_LANGUAGE_REPOS.copy()
    
    # Load and merge custom languages
    try:
        custom_langs = load_custom_languages(LANGUAGES_FILE)
        for lang_name, lang_info in custom_langs.items():
            lang_key = lang_name.lower()
            
            # Update full config map
            full_map[lang_key] = lang_info
            
            # Update repo-only map (extract repo from config)
            if lang_info.get("repo"):
                repo_map[lang_key] = lang_info["repo"]
    except FileNotFoundError:
        logger.info(f"No custom languages file at '{LANGUAGES_FILE}', using defaults only")
    except Exception as e:
        logger.warning(f"Error loading custom languages: {e}")
    
    return full_map, repo_map


# Initialize both maps at module load time
_LANGUAGE_MAP, _LANGUAGE_REPO_MAP = _build_language_maps()

# Aliases for backward compatibility
LANGUAGE_MAP = _LANGUAGE_MAP
LANGUAGE_REPO_MAP = _LANGUAGE_REPO_MAP


# =============================================================================
# PUBLIC API
# =============================================================================

def get_language_map() -> Dict[str, Dict[str, Any]]:
    """Get the full language configuration map (dict values)."""
    return _LANGUAGE_MAP


def get_language_repo_map() -> Dict[str, str]:
    """Get the language-to-repo mapping (string values only)."""
    return _LANGUAGE_REPO_MAP


def get_repo_for_language(language: str) -> Optional[str]:
    """Get the HuggingFace repo for a language."""
    lang_lower = language.lower()
    return _LANGUAGE_REPO_MAP.get(lang_lower)


def is_onnx_model(language: str) -> bool:
    """Check if the model for a language uses ONNX format."""
    lang_lower = language.lower()
    lang_info = _LANGUAGE_MAP.get(lang_lower)
    return lang_info.get("onnx", False) if lang_info else False


def get_language_descriptions() -> Dict[str, Optional[str]]:
    """Get descriptions for all languages."""
    return {
        lang: info.get("description") 
        for lang, info in _LANGUAGE_MAP.items()
    }