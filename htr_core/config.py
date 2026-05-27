"""Language configuration loader for dynamic HTR language extension using JSON format."""
import json
import logging
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from transformers import AutoConfig
from datetime import datetime

logger = logging.getLogger("htr_core.config")

# Default built-in languages
DEFAULT_LANGUAGES: Dict[str, Tuple[str, Optional[str]]] = {
    "estonian": ("Kansallisarkisto/estonian-large-handwritten", "Estonian 19th-century manuscripts"),
    "finnish": ("Kansallisarkisto/multicentury-htr-model", "Finnish multi-century HTR"),
    "swedish": ("Kansallisarkisto/multicentury-htr-model", "Swedish multi-century HTR"),
    "latvian": ("Kansallisarkisto/latvian-large-handwritten", "Latvian historical texts"),
}

# Configuration: JSON-only (removed .txt support)
LANGUAGES_FILE = os.getenv("HTR_LANGUAGES_FILE", "languages.json")
CACHE_DIR = Path(os.getenv("HTR_CACHE_DIR", ".htr_cache"))
VALIDATION_CACHE_FILE = CACHE_DIR / "validation_cache.json"

# Thread-safe lock for cache operations
_CACHE_LOCK = threading.Lock()
_VALIDATION_CACHE: Optional[Dict[str, Dict[str, Any]]] = None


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
    
    # Check cache first
    if repo_id in cache:
        entry = cache[repo_id]
        # Keep cached entries for 7 days
        cache_age_days = 7
        if entry.get("valid", False) or (datetime.now().timestamp() - entry.get("timestamp", 0) < cache_age_days * 86400):
            logger.debug(f"Cache hit for '{repo_id}'")
            return entry
    
    # Not in cache or expired - perform validation
    logger.debug(f"Cache miss for '{repo_id}' - validating via Hugging Face API")
    entry = {
        "valid": False,
        "repo_id": repo_id,
        "model_type": None,
        "architecture": None,
        "transformers_version": None,
        "timestamp": int(datetime.now().timestamp()),
    }
    
    try:
        # Fetch config (lightweight, no model download)
        config = AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
        
        # Validate that it's a VisionEncoderDecoderModel-based architecture
        mro = [str(base) for base in config.__class__.__mro__]
        is_vision_decoder = any("VisionEncoderDecoder" in str(base) for base in config.__class__.__mro__)
        
        if not is_vision_decoder:
            logger.warning(f"Repo '{repo_id}' is not a VisionEncoderDecoderModel - skipping")
            return entry
        
        # Extract metadata
        entry.update({
            "valid": True,
            "model_type": getattr(config, "model_type", None),
            "architecture": config.architectures[0] if hasattr(config, "architectures") and config.architectures else None,
            "transformers_version": getattr(config, "transformers_version", None),
        })
        
        # Update cache
        cache[repo_id] = entry
        _save_validation_cache()
        
    except Exception as e:
        logger.warning(f"Invalid Hugging Face repo for language '{repo_id}': {e}")
    
    return entry


def load_custom_languages(path: str = LANGUAGES_FILE) -> Dict[str, Tuple[str, Optional[str]]]:
    """
    Load language mappings from a .json file.
    
    File format:
        {
            "estonian": {
                "repo": "Kansallisarkisto/estonian-large-handwritten",
                "description": "Estonian 19th-century manuscripts"
            },
            "cyrillic": "Kansallisarkisto/cyrillic-large-handwritten-onnx"
        }

    Returns: Dict[language_name, (repo_id, description)]
    """
    custom_langs: Dict[str, Tuple[str, Optional[str]]] = {}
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
            # Skip comments or special keys
            if lang_name.startswith("_") or lang_name.startswith("#"):
                continue
            
            lang_name = lang_name.lower().strip()
            repo_id: str
            description: Optional[str] = None
            
            if isinstance(repo_spec, str):
                # Simple format: "language": "repo_id"
                repo_id = repo_spec
            elif isinstance(repo_spec, dict):
                # Extended format: "language": {"repo": "id", "description": "..."}
                repo_id = repo_spec.get("repo", "").strip()
                description = repo_spec.get("description")
                if not repo_id:
                    raise ValueError(f"Entry for '{lang_name}' missing 'repo' field in '{path}'")
            else:
                raise ValueError(
                    f"Entry for '{lang_name}' has invalid type: {type(repo_spec).__name__}. "
                    "Expected string or object with 'repo' field."
                )
            
            # Validate the repo
            metadata = _validate_repo_metadata(repo_id)
            if not metadata["valid"]:
                raise ValueError(
                    f"Repo for language '{lang_name}' is invalid: '{repo_id}'. "
                    "Ensure it's a valid TrOCR model (VisionEncoderDecoder) on Hugging Face."
                )
            
            custom_langs[lang_name] = (repo_id, description)
            logger.info(f"✅ Added custom language: '{lang_name}' → '{repo_id}'")
            
    except (json.JSONDecodeError, IOError, ValueError) as e:
        logger.error(f"Failed to parse languages file at '{path}': {e}")
        raise

    return custom_langs


def get_language_map() -> Dict[str, str]:
    """
    Get final merged language map: built-in + custom.
    Only returns {lang: repo_id} — descriptions are logged at load time.
    """
    custom = load_custom_languages()
    
    # Validate built-in repos too
    validated_builtin: Dict[str, str] = {}
    for lang, (repo, _) in DEFAULT_LANGUAGES.items():
        metadata = _validate_repo_metadata(repo)
        if metadata["valid"]:
            validated_builtin[lang] = repo
        else:
            logger.warning(f"Builtin language '{lang}' has invalid repo '{repo}' - skipping")
    
    return {**validated_builtin, **{k: v[0] for k, v in custom.items()}}


def get_language_descriptions() -> Dict[str, Optional[str]]:
    """Return {lang: description} for documentation/debugging."""
    custom = load_custom_languages()
    return {**DEFAULT_LANGUAGES, **custom}


def list_languages_with_metadata() -> Dict[str, Dict[str, Any]]:
    """
    Get full language metadata including validation details.
    Returns: {lang: {"repo": repo_id, "description": str, "validated": bool, ...}}
    """
    result: Dict[str, Dict[str, Any]] = {}
    
    # Process built-in languages
    for lang, (repo, desc) in DEFAULT_LANGUAGES.items():
        metadata = _validate_repo_metadata(repo)
        result[lang] = {
            "repo": repo,
            "description": desc,
            "validated": metadata["valid"],
            "model_type": metadata.get("model_type"),
            "architecture": metadata.get("architecture"),
        }
    
    # Process custom languages
    custom = load_custom_languages()
    for lang, (repo, desc) in custom.items():
        metadata = _validate_repo_metadata(repo)
        result[lang] = {
            "repo": repo,
            "description": desc,
            "validated": metadata["valid"],
            "model_type": metadata.get("model_type"),
            "architecture": metadata.get("architecture"),
        }
    
    return result


def clear_validation_cache() -> int:
    """Clear the validation cache and return number of entries removed."""
    global _VALIDATION_CACHE
    count = 0
    
    with _CACHE_LOCK:
        if _VALIDATION_CACHE:
            count = len(_VALIDATION_CACHE)
            _VALIDATION_CACHE.clear()
        
        cache_path = VALIDATION_CACHE_FILE
        if cache_path.exists():
            try:
                cache_path.unlink()
                logger.info(f"Cleared validation cache at '{cache_path}'")
            except IOError as e:
                logger.warning(f"Could not delete cache file '{cache_path}': {e}")
    
    return count


# ✅ Re-export for convenience (e.g., FastAPI enum building)
LANGUAGE_MAP = get_language_map()