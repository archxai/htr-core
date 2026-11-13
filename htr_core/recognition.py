# htr_core/recognition.py
"""
Text recognition module for HTR using TrOCR.

Supports PyTorch and ONNX models with automatic backend selection. Includes a
shared LRU model cache and explicit backend cleanup for GPU memory management.
"""

import gc
import hashlib
import logging
import os
import shutil
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderConfig,
    VisionEncoderDecoderModel,
)
from transformers.models.vit.modeling_vit import (
    ViTEmbeddings,
    ViTPatchEmbeddings,
)

from . import gpu
from .config import HTR_BATCH_SIZE, ONNX_THREADS


logger = logging.getLogger("htr_core.recognition")

IMG_HEIGHT, IMG_WIDTH = 192, 1024

_PATCH_APPLIED = False
_PATCH_LOCK = Lock()
_ONNX_MATERIALIZE_LOCK = Lock()
_ONNX_RUNTIME_LOCK = Lock()
_ONNX_RUNTIME_INITIALIZED = False

# Enable ONNX external-data loading before any ONNX Runtime operations.
os.environ["ONNXRUNTIME_ALLOW_EXTERNAL_DATA"] = "1"


# =============================================================================
# SHARED MODEL CACHE WITH LRU EVICTION
# =============================================================================

# 0 disables caching. 1 keeps only the most recently used model loaded.
MAX_CACHED_MODELS = max(0, int(os.getenv("HTR_MAX_CACHED_MODELS", "2")))

# key -> (backend instance, last-used timestamp)
_model_cache: OrderedDict[str, Tuple[Any, float]] = OrderedDict()
_model_cache_lock = Lock()


def _make_cache_key(repo_id: str, backend_type: str, device: str) -> str:
    """Generate a unique cache key for a model configuration."""
    return f"{repo_id}:{backend_type}:{device}"


def _log_cuda_memory(context: str) -> None:
    """Log memory owned by PyTorch's CUDA allocator, when CUDA is available."""
    if not torch.cuda.is_available():
        return

    try:
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        logger.info(
            "CUDA memory after %s | torch_allocated=%.1f MiB | "
            "torch_reserved=%.1f MiB",
            context,
            allocated,
            reserved,
        )
    except Exception as exc:
        logger.debug("Could not read CUDA memory statistics: %s", exc)


def _release_backend(backend: Any, cache_key: str) -> None:
    """Close one backend outside the cache lock."""
    try:
        backend.close()
        logger.info("Closed model backend: %s", cache_key)
    except Exception as exc:
        logger.warning("Error closing model %s: %s", cache_key, exc)


def _evict_lru_models(keep_count: int = MAX_CACHED_MODELS) -> None:
    """Evict LRU models until at most ``keep_count`` entries remain."""
    keep_count = max(0, int(keep_count))
    evicted: List[Tuple[str, Any]] = []

    # Only mutate the shared collection while holding the lock. Destruction of
    # CUDA/ORT objects happens after releasing it to avoid lock inversion and
    # long critical sections.
    with _model_cache_lock:
        while len(_model_cache) > keep_count:
            key, (backend, _) = _model_cache.popitem(last=False)
            evicted.append((key, backend))

    for key, backend in evicted:
        _release_backend(backend, key)

    if evicted:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _log_cuda_memory("LRU eviction")
        logger.info(
            "Evicted %d model(s); cache now contains %d model(s)",
            len(evicted),
            _get_model_cache_size(),
        )


def _get_model_cache_size() -> int:
    with _model_cache_lock:
        return len(_model_cache)


# helper function for cache check:

def _is_backend_valid(backend: Any) -> bool:
    """Check if a backend is still valid (not closed)."""
    if backend is None:
        return False
    # Check both wrapper and underlying backend
    if hasattr(backend, '_closed'):
        return not backend._closed
    if hasattr(backend, '_backend') and backend._backend is not None:
        return not getattr(backend._backend, '_closed', False)
    return True


# Modify _get_cached_model to validate the backend:

def _get_cached_model(
    repo_id: str,
    backend_type: str,
    device: str,
) -> Optional[Any]:
    """Return a cached backend and mark it as most recently used."""
    key = _make_cache_key(repo_id, backend_type, device)

    with _model_cache_lock:
        entry = _model_cache.pop(key, None)
        if entry is None:
            logger.debug("Cache MISS for model: %s", key)
            return None

        backend, _ = entry
        
        # Validate that the backend is still open and usable
        if not _is_backend_valid(backend):
            logger.info(
                "Cached backend for %s is closed; removing from cache and reloading",
                key,
            )
            _release_backend(backend, f"stale:{key}")
            return None

        _model_cache[key] = (backend, time.time())

    logger.debug("Cache HIT for model: %s", key)
    return backend


def _cache_model(
    repo_id: str,
    backend_type: str,
    device: str,
    backend: Any,
) -> None:
    """Add a backend to the cache and evict LRU entries when necessary."""
    key = _make_cache_key(repo_id, backend_type, device)

    if MAX_CACHED_MODELS == 0:
        logger.info(
            "Model cache disabled (HTR_MAX_CACHED_MODELS=0); not caching %s",
            key,
        )
        return

    replaced_backend = None

    with _model_cache_lock:
        old_entry = _model_cache.pop(key, None)
        if old_entry is not None and old_entry[0] is not backend:
            replaced_backend = old_entry[0]

        _model_cache[key] = (backend, time.time())
        cache_size = len(_model_cache)

    if replaced_backend is not None:
        _release_backend(replaced_backend, f"replaced:{key}")

    if cache_size > MAX_CACHED_MODELS:
        _evict_lru_models(MAX_CACHED_MODELS)

    logger.info(
        "Cached model: %s (cache size: %d/%d)",
        key,
        _get_model_cache_size(),
        MAX_CACHED_MODELS,
    )


def _remove_cached_backend(
    repo_id: str,
    backend_type: str,
    device: str,
    expected_backend: Optional[Any] = None,
) -> Optional[Any]:
    """Remove and return a model from cache without closing it."""
    key = _make_cache_key(repo_id, backend_type, device)

    with _model_cache_lock:
        entry = _model_cache.get(key)
        if entry is None:
            return None

        backend, _ = entry
        if expected_backend is not None and backend is not expected_backend:
            return None

        _model_cache.pop(key, None)
        return backend


def _clear_model_cache() -> None:
    """Clear and close every cached model."""
    with _model_cache_lock:
        entries = list(_model_cache.items())
        _model_cache.clear()

    for key, (backend, _) in entries:
        _release_backend(backend, key)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _log_cuda_memory("full model-cache clear")
    logger.info("Model cache cleared (%d model(s) closed)", len(entries))


# =============================================================================
# ONNX RUNTIME INITIALIZATION AND MODEL MATERIALIZATION
# =============================================================================


def _initialize_onnx_runtime():
    global _ONNX_RUNTIME_INITIALIZED
    import onnxruntime

    with _ONNX_RUNTIME_LOCK:
        if _ONNX_RUNTIME_INITIALIZED:
            return onnxruntime

        logger.info(
            "Initializing ONNX Runtime | version=%s | torch=%s | "
            "torch_cuda=%s | cuda_available=%s",
            onnxruntime.__version__,
            torch.__version__,
            torch.version.cuda,
            torch.cuda.is_available(),
        )

        try:
            onnxruntime.preload_dlls(directory="")
            logger.info("Preloaded CUDA and cuDNN libraries from NVIDIA packages")
        except AttributeError:
            logger.warning(
                "onnxruntime.preload_dlls() is unavailable in ONNX Runtime %s",
                onnxruntime.__version__,
            )
        except Exception as exc:
            logger.warning("Could not preload ONNX Runtime CUDA libraries: %s", exc)

        logger.info(
            "Available ONNX Runtime providers after preload: %s",
            onnxruntime.get_available_providers(),
        )
        _ONNX_RUNTIME_INITIALIZED = True
        return onnxruntime


def _same_file_size(source: Path, target: Path) -> bool:
    try:
        return (
            source.exists()
            and target.exists()
            and source.stat().st_size == target.stat().st_size
        )
    except OSError:
        return False


def _copy_real_file(source: Path, target: Path) -> None:
    """Copy a regular file or symlink target atomically as a real file."""
    if not source.exists():
        raise FileNotFoundError(f"Source file does not exist: {source}")

    target.parent.mkdir(parents=True, exist_ok=True)
    if _same_file_size(source, target) and not target.is_symlink():
        return

    temporary_target = target.with_name(f"{target.name}.tmp")
    if temporary_target.exists() or temporary_target.is_symlink():
        temporary_target.unlink()

    try:
        shutil.copy2(source, temporary_target, follow_symlinks=True)
        if temporary_target.is_symlink():
            raise RuntimeError(
                f"Materialized file is unexpectedly still a symlink: "
                f"{temporary_target}"
            )
        if temporary_target.stat().st_size != source.stat().st_size:
            raise RuntimeError(
                f"Copied file size does not match source: "
                f"{source} -> {temporary_target}"
            )
        os.replace(temporary_target, target)
    except Exception:
        if temporary_target.exists() or temporary_target.is_symlink():
            temporary_target.unlink(missing_ok=True)
        raise


def _materialize_onnx_model(model_path: str) -> str:
    """Copy an ONNX model and external data into one real-file directory."""
    source_model = Path(model_path)
    if not source_model.exists():
        raise FileNotFoundError(f"ONNX model does not exist: {source_model}")

    source_data = Path(f"{model_path}.data")
    has_external_data = source_data.exists()
    key_parts = [str(source_model.resolve()), str(source_model.stat().st_size)]

    if has_external_data:
        key_parts.extend(
            [str(source_data.resolve()), str(source_data.stat().st_size)]
        )

    cache_key = hashlib.sha256("|".join(key_parts).encode("utf-8")).hexdigest()[:20]
    materialized_root = Path(
        os.environ.get(
            "ARCHXAI_ONNX_MATERIALIZED_DIR",
            os.path.join(tempfile.gettempdir(), "archxai_onnx_models"),
        )
    )
    target_dir = materialized_root / cache_key
    target_model = target_dir / source_model.name
    target_data = target_dir / source_data.name

    with _ONNX_MATERIALIZE_LOCK:
        target_dir.mkdir(parents=True, exist_ok=True)
        _copy_real_file(source_model, target_model)
        if has_external_data:
            _copy_real_file(source_data, target_data)

    if not target_model.exists() or target_model.is_symlink():
        raise RuntimeError(f"Invalid materialized ONNX model: {target_model}")
    if has_external_data and (not target_data.exists() or target_data.is_symlink()):
        raise RuntimeError(f"Invalid materialized ONNX external data: {target_data}")

    logger.info("Using materialized ONNX model: %s", target_model)
    if has_external_data:
        logger.info("Using materialized ONNX external data: %s", target_data)
    return str(target_model)


def _resolve_onnx_providers(device: str) -> List[str]:
    """Build the ONNX Runtime provider list for the requested device."""
    onnxruntime = _initialize_onnx_runtime()
    available = onnxruntime.get_available_providers()
    forced = os.getenv("ARCHXAI_ONNX_PROVIDERS", "").strip()

    if forced:
        providers = [
            item.strip()
            for item in forced.replace(",", " ").split()
            if item.strip()
        ]
        unavailable = [item for item in providers if item not in available]
        if unavailable:
            raise RuntimeError(
                "Explicitly requested ONNX providers are unavailable: "
                f"{unavailable}. Available providers: {available}."
            )
    elif device == "cpu":
        providers = ["CPUExecutionProvider"]
    elif device in ("directml", "dml"):
        providers = [
            item
            for item in ("DmlExecutionProvider", "CPUExecutionProvider")
            if item in available
        ]
    elif device.startswith("rocm"):
        providers = [
            item
            for item in ("ROCMExecutionProvider", "CPUExecutionProvider")
            if item in available
        ]
    else:
        providers = [
            item
            for item in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if item in available
        ]

    if not forced and "CPUExecutionProvider" in available:
        if "CPUExecutionProvider" not in providers:
            providers.append("CPUExecutionProvider")

    if not providers:
        raise RuntimeError(
            f"No usable ONNX providers for device={device}. Available: {available}."
        )

    logger.info("Resolved ONNX providers for device=%s: %s", device, providers)
    return providers


def _patch_vit_embeddings() -> None:
    """Apply ViT patches needed by models with non-standard image sizes."""
    global _PATCH_APPLIED

    with _PATCH_LOCK:
        if _PATCH_APPLIED:
            return
        try:
            original_embeddings_forward = ViTEmbeddings.forward

            def universal_patch_forward(self, pixel_values):
                return self.projection(pixel_values).flatten(2).transpose(1, 2)

            def universal_embeddings_forward(self, *args, **kwargs):
                kwargs["interpolate_pos_encoding"] = True
                return original_embeddings_forward(self, *args, **kwargs)

            ViTPatchEmbeddings.forward = universal_patch_forward
            ViTEmbeddings.forward = universal_embeddings_forward
            _PATCH_APPLIED = True
            logger.info("ViT embedding patches applied")
        except Exception as exc:
            logger.warning("Could not apply ViT patches: %s", exc)


# =============================================================================
# ONNX RECOGNITION
# =============================================================================


def _onnx_generate_with_confidence(
    decoder,
    encoder_outputs: np.ndarray,
    batch_size: int,
    config: VisionEncoderDecoderConfig,
    max_length: int = 128,
) -> Tuple[np.ndarray, float]:
    decoder_input_ids = np.full(
        (batch_size, 1), config.decoder_start_token_id, dtype=np.int64
    )
    finished = np.zeros(batch_size, dtype=bool)
    token_probs: List[float] = []

    for _ in range(max_length):
        decoder_outputs = decoder.run(
            None,
            {
                "input_ids": decoder_input_ids,
                "encoder_hidden_states": encoder_outputs,
            },
        )[0]
        next_token_logits = decoder_outputs[:, -1, :]
        exp_logits = np.exp(
            next_token_logits - np.max(next_token_logits, axis=-1, keepdims=True)
        )
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        next_tokens = np.argmax(next_token_logits, axis=-1)
        token_prob = float(probs[0, next_tokens[0]])

        was_finished = finished.copy()
        just_finished = next_tokens == config.eos_token_id
        if not was_finished[0] and not just_finished[0]:
            token_probs.append(token_prob)

        finished |= just_finished
        next_tokens[finished] = config.pad_token_id
        decoder_input_ids = np.concatenate(
            [decoder_input_ids, next_tokens.reshape(-1, 1)], axis=1
        )
        if np.all(finished):
            break

    confidence = float(np.mean(token_probs)) if token_probs else 0.0
    return decoder_input_ids, confidence


def _onnx_predict_text(
    image: Image.Image,
    processor: TrOCRProcessor,
    encoder,
    decoder,
    config: VisionEncoderDecoderConfig,
) -> Tuple[str, float]:
    pixel_values = processor([image], return_tensors="pt").pixel_values.numpy()
    encoder_outputs = encoder.run(None, {"pixel_values": pixel_values})[0]
    generated_ids, confidence = _onnx_generate_with_confidence(
        decoder, encoder_outputs, pixel_values.shape[0], config
    )
    texts = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    text = texts[0].strip() if texts and texts[0] else ""
    return (text, confidence) if text else ("", 0.0)


def _create_onnx_session_options(enable_optimizations: bool = True):
    onnxruntime = _initialize_onnx_runtime()
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        if enable_optimizations
        else onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    configured_threads = max(1, int(ONNX_THREADS))
    options.intra_op_num_threads = configured_threads
    options.inter_op_num_threads = min(4, max(1, configured_threads // 2))
    options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    return options


def _load_onnx_model(model_path: str, providers: List[str]):
    onnxruntime = _initialize_onnx_runtime()
    safe_model_path = _materialize_onnx_model(model_path)
    available = onnxruntime.get_available_providers()
    requested = [item for item in providers if item in available]

    if "CPUExecutionProvider" in available and "CPUExecutionProvider" not in requested:
        requested.append("CPUExecutionProvider")
    if not requested:
        raise RuntimeError(
            f"None of the requested providers are available. Requested: {providers}; "
            f"available: {available}."
        )

    first_error = None
    try:
        session = onnxruntime.InferenceSession(
            safe_model_path,
            sess_options=_create_onnx_session_options(True),
            providers=requested,
        )
        logger.info("Actual ONNX providers for %s: %s", safe_model_path, session.get_providers())
        return session
    except Exception as exc:
        first_error = exc
        logger.warning("Optimized ONNX load failed for %s: %s", safe_model_path, exc)

    try:
        session = onnxruntime.InferenceSession(
            safe_model_path,
            sess_options=_create_onnx_session_options(False),
            providers=requested,
        )
        logger.info(
            "Actual ONNX providers after fallback for %s: %s",
            safe_model_path,
            session.get_providers(),
        )
        return session
    except Exception as final_error:
        raise RuntimeError(
            "Failed to load ONNX model. "
            f"Original path: {model_path}. Materialized path: {safe_model_path}. "
            f"Providers: {requested}. First error: {first_error}. "
            f"Final error: {final_error}."
        ) from final_error


class TextRecognitionONNX:
    """ONNX-based text recognition for CUDA or CPU execution."""

    def __init__(self, model_path: str, device: str = "cpu", batch_size: int = 10):
        self.model_path = model_path
        self.device = device
        self.batch_size = batch_size
        self.processor = None
        self.encoder = None
        self.decoder = None
        self.config = None
        self.providers = None
        self._closed = False
        self._load_model()

    def _load_model(self) -> None:
        logger.info("Loading ONNX recognition model from %s", self.model_path)
        try:
            local_path = snapshot_download(repo_id=self.model_path)
        except Exception as download_error:
            if os.path.isdir(self.model_path):
                local_path = self.model_path
            else:
                raise RuntimeError(
                    f"Could not download ONNX model {self.model_path}"
                ) from download_error

        onnxruntime = _initialize_onnx_runtime()
        available = onnxruntime.get_available_providers()
        providers = _resolve_onnx_providers(self.device)
        self.providers = providers

        logger.info("Available ONNX providers: %s", available)
        logger.info("Selected ONNX providers: %s", providers)

        self.processor = TrOCRProcessor.from_pretrained(
            local_path,
            use_fast=True,
            do_resize=True,
            size={"height": IMG_HEIGHT, "width": IMG_WIDTH},
        )
        self.config = VisionEncoderDecoderConfig.from_pretrained(local_path)

        encoder_path = os.path.join(local_path, "encoder_model.onnx")
        decoder_path = os.path.join(local_path, "decoder_model.onnx")
        if not os.path.isfile(encoder_path):
            raise FileNotFoundError(f"Encoder model not found: {encoder_path}")
        if not os.path.isfile(decoder_path):
            raise FileNotFoundError(f"Decoder model not found: {decoder_path}")

        self.encoder = _load_onnx_model(encoder_path, providers)
        try:
            self.decoder = _load_onnx_model(decoder_path, providers)
        except Exception:
            # Do not leave the encoder session resident if decoder loading fails.
            encoder = self.encoder
            self.encoder = None
            del encoder
            gc.collect()
            raise

        encoder_providers = self.encoder.get_providers()
        decoder_providers = self.decoder.get_providers()
        self.providers = {
            "encoder": encoder_providers,
            "decoder": decoder_providers,
        }

        if encoder_providers != decoder_providers:
            logger.warning(
                "Encoder and decoder use different providers | encoder=%s | decoder=%s",
                encoder_providers,
                decoder_providers,
            )

        requested_cuda = self.device.startswith("cuda") or self.device == "gpu"
        if requested_cuda and (
            "CUDAExecutionProvider" not in encoder_providers
            or "CUDAExecutionProvider" not in decoder_providers
        ):
            logger.warning(
                "CUDA requested but ONNX Runtime fell back to CPU | encoder=%s | "
                "decoder=%s",
                encoder_providers,
                decoder_providers,
            )

        logger.info(
            "ONNX recognition model loaded | model=%s | encoder=%s | decoder=%s",
            self.model_path,
            encoder_providers,
            decoder_providers,
        )

    def _ensure_open(self) -> None:
        if self._closed or self.encoder is None or self.decoder is None:
            raise RuntimeError(f"ONNX backend is closed: {self.model_path}")

    def recognize_single_line(self, image: Image.Image) -> Tuple[str, float]:
        self._ensure_open()
        try:
            return _onnx_predict_text(
                image, self.processor, self.encoder, self.decoder, self.config
            )
        except Exception as exc:
            logger.error("ONNX recognition failed: %s", exc)
            return "", 0.0

    def recognize_batch(self, images: List[Image.Image]) -> List[Tuple[str, float]]:
        self._ensure_open()
        if not images:
            return []
        return [self.recognize_single_line(image) for image in images]

    def get_model_metadata(self) -> Dict[str, Any]:
        configured_threads = max(1, int(ONNX_THREADS))
        return {
            "model_id": self.model_path,
            "architecture": "VisionEncoderDecoder (ONNX)",
            "format": "ONNX",
            "version_string": f"{self.model_path}@onnx",
            "providers": self.providers,
            "thread_config": {
                "intra_op": configured_threads,
                "inter_op": min(4, max(1, configured_threads // 2)),
            },
        }

    def close(self) -> None:
        """Destroy ORT sessions. PyTorch empty_cache cannot free ORT memory."""
        if self._closed:
            return
        self._closed = True

        encoder = self.encoder
        decoder = self.decoder
        processor = self.processor
        config = self.config

        self.encoder = None
        self.decoder = None
        self.processor = None
        self.config = None
        self.providers = None

        del encoder, decoder, processor, config
        gc.collect()
        logger.info("Destroyed ONNX sessions for model: %s", self.model_path)


# =============================================================================
# PYTORCH RECOGNITION
# =============================================================================


class TextRecognitionPyTorch:
    """PyTorch-based text recognition using TrOCR."""

    def __init__(self, model_path: str, device: str = "cpu", batch_size: int = 1):
        self.model_path = model_path
        self.device = device
        self.batch_size = batch_size
        self.processor = None
        self.model = None
        self.torch_device = None
        self._closed = False
        _patch_vit_embeddings()
        self._load_model()

    def _load_model(self) -> None:
        logger.info("Loading PyTorch recognition model from %s", self.model_path)
        try:
            local_path = snapshot_download(repo_id=self.model_path)
        except Exception as download_error:
            if os.path.isdir(self.model_path):
                local_path = self.model_path
            else:
                raise RuntimeError(
                    f"Could not download PyTorch model {self.model_path}"
                ) from download_error

        self.processor = TrOCRProcessor.from_pretrained(
            local_path,
            do_resize=True,
            size={"height": IMG_HEIGHT, "width": IMG_WIDTH},
        )
        self.torch_device = gpu.to_torch_device(self.device)
        self.model = VisionEncoderDecoderModel.from_pretrained(local_path).to(
            self.torch_device
        )
        self.model.eval()
        logger.info("PyTorch model loaded: %s on %s", self.model_path, self.torch_device)

    def _ensure_open(self) -> None:
        if self._closed or self.model is None:
            raise RuntimeError(f"PyTorch backend is closed: {self.model_path}")

    def recognize_single_line(self, image: Image.Image) -> Tuple[str, float]:
        self._ensure_open()
        pixel_values = None
        outputs = None
        scores_tuple = None

        try:
            pixel_values = self.processor(
                [image], return_tensors="pt"
            ).pixel_values.to(self.torch_device)

            with torch.inference_mode():
                outputs = self.model.generate(
                    pixel_values,
                    max_new_tokens=128,
                    use_cache=True,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

                generated_ids = outputs.sequences[0]
                scores_tuple = outputs.scores
                text = self.processor.batch_decode(
                    [generated_ids], skip_special_tokens=True
                )[0].strip()

                if not text:
                    return "", 0.0

                eos_token_id = self.processor.tokenizer.eos_token_id
                token_probs: List[float] = []
                for index in range(min(len(scores_tuple), len(generated_ids) - 1)):
                    token_id = generated_ids[index + 1]
                    if int(token_id.item()) == eos_token_id:
                        break
                    probability = F.softmax(scores_tuple[index][0], dim=-1)[
                        token_id
                    ].item()
                    token_probs.append(probability)

                confidence = float(np.mean(token_probs)) if token_probs else 0.0
                return text, confidence
        finally:
            del scores_tuple, outputs, pixel_values

    def recognize_batch(self, images: List[Image.Image]) -> List[Tuple[str, float]]:
        self._ensure_open()
        if not images:
            return []

        results: List[Tuple[str, float]] = []
        configured_batch_size = max(1, int(HTR_BATCH_SIZE))
        batch_size = min(configured_batch_size, len(images))

        for start in range(0, len(images), batch_size):
            pixel_values = None
            outputs = None
            scores_tuple = None

            try:
                batch = images[start : start + batch_size]
                pixel_values = self.processor(
                    batch, return_tensors="pt"
                ).pixel_values.to(self.torch_device)

                with torch.inference_mode():
                    outputs = self.model.generate(
                        pixel_values,
                        max_new_tokens=128,
                        use_cache=True,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )
                    generated_ids = outputs.sequences
                    scores_tuple = outputs.scores
                    eos_token_id = self.processor.tokenizer.eos_token_id

                    for row, gen_ids in enumerate(generated_ids):
                        text = self.processor.batch_decode(
                            [gen_ids], skip_special_tokens=True
                        )[0].strip()
                        if not text:
                            results.append(("", 0.0))
                            continue

                        token_probs: List[float] = []
                        for index in range(
                            min(len(scores_tuple), len(gen_ids) - 1)
                        ):
                            token_id = gen_ids[index + 1]
                            if int(token_id.item()) == eos_token_id:
                                break
                            probability = F.softmax(
                                scores_tuple[index][row], dim=-1
                            )[token_id].item()
                            token_probs.append(probability)

                        confidence = (
                            float(np.mean(token_probs)) if token_probs else 0.0
                        )
                        results.append((text, confidence))
            finally:
                del scores_tuple, outputs, pixel_values

        return results

    def get_model_metadata(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_path,
            "architecture": "VisionEncoderDecoder (PyTorch)",
            "format": "PyTorch",
            "version_string": f"{self.model_path}@pytorch",
            "device": str(self.torch_device),
        }

    def close(self) -> None:
        """Move the model off CUDA, delete references, and empty Torch cache."""
        if self._closed:
            return
        self._closed = True

        model = self.model
        processor = self.processor
        self.model = None
        self.processor = None

        try:
            if model is not None:
                model.to("cpu")
        except Exception as exc:
            logger.warning("Could not move model %s to CPU: %s", self.model_path, exc)

        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _log_cuda_memory(f"closing PyTorch model {self.model_path}")
        logger.info("Closed PyTorch model: %s", self.model_path)


# =============================================================================
# UNIFIED WRAPPER
# =============================================================================


class TextRecognition:
    """Unified wrapper for ONNX and PyTorch recognition backends."""

    def __init__(
        self,
        repo: str,
        device: str = "cpu",
        force_backend: Optional[str] = None,
    ):
        self.repo = repo
        self.device = device
        self.force_backend = force_backend
        self._backend = None
        self._backend_type: Optional[str] = None
        self._closed = False
        self._init_backend()

    def _init_backend(self) -> None:
        if self.force_backend not in (None, "onnx", "pytorch"):
            raise ValueError(
                "force_backend must be None, 'onnx', or 'pytorch', got "
                f"{self.force_backend!r}"
            )

        backend_type = self.force_backend or "onnx"
        cached = _get_cached_model(self.repo, backend_type, self.device)
        if cached is not None:
            self._backend = cached
            self._backend_type = backend_type
            logger.info(
                "Reusing cached %s model | repo=%s | device=%s",
                backend_type,
                self.repo,
                self.device,
            )
            return

        if backend_type == "onnx":
            try:
                backend = TextRecognitionONNX(self.repo, device=self.device)
            except Exception:
                if self.force_backend == "onnx":
                    raise
                logger.exception(
                    "Automatic ONNX backend initialization failed; trying PyTorch"
                )
                backend_type = "pytorch"
                cached = _get_cached_model(self.repo, backend_type, self.device)
                backend = cached or TextRecognitionPyTorch(
                    self.repo, device=self.device
                )
        else:
            backend = TextRecognitionPyTorch(self.repo, device=self.device)

        self._backend = backend
        self._backend_type = backend_type
        _cache_model(self.repo, backend_type, self.device, backend)

        logger.info(
            "TextRecognition initialized | backend=%s | repo=%s | device=%s",
            backend_type,
            self.repo,
            self.device,
        )

    def _ensure_open(self) -> None:
        if self._closed or self._backend is None:
            raise RuntimeError(f"TextRecognition wrapper is closed: {self.repo}")

   

    def _is_backend_usable(self) -> bool:
        """Check if the backend is still usable (not closed)."""
        if self._backend is None:
            return False
        # Check wrapper's _closed flag
        if hasattr(self._backend, '_closed'):
            return not self._backend._closed
        # Check underlying backend's _closed flag
        if hasattr(self._backend, '_backend') and self._backend._backend is not None:
            underlying = self._backend._backend
            if hasattr(underlying, '_closed'):
                return not underlying._closed
        # Check if model is None (another indicator of closed state)
        if hasattr(self._backend, 'model') and self._backend.model is None:
            return False
        return True

    def recognize_batch(self, images: List[Image.Image]) -> List[Tuple[str, float]]:
        self._ensure_open()
        
        # If backend was closed (e.g., by LRU eviction), reinitialize
        if not self._is_backend_usable():
            logger.info(
                "Backend for %s is no longer usable; reinitializing",
                self.repo,
            )
            self._init_backend()
        
        self._ensure_open()
        return self._backend.recognize_batch(images)

    def recognize_single_line(self, image: Image.Image) -> Tuple[str, float]:
        self._ensure_open()
        
        if not self._is_backend_usable():
            logger.info(
                "Backend for %s is no longer usable; reinitializing",
                self.repo,
            )
            self._init_backend()
        
        self._ensure_open()
        return self._backend.recognize_single_line(image)

    def get_model_metadata(self) -> Dict[str, Any]:
        self._ensure_open()
        return self._backend.get_model_metadata()

    def close(self, unload: bool = False) -> None:
        """
        Release this wrapper.

        With unload=False, a cached backend remains alive for reuse. With
        unload=True, this exact backend is removed from the cache and closed.
        Non-cached backends are always closed because no cache owns them.
        """
        if self._closed:
            return
        self._closed = True

        backend = self._backend
        backend_type = self._backend_type
        self._backend = None
        self._backend_type = None

        if backend is None or backend_type is None:
            return

        cached_backend = _remove_cached_backend(
            self.repo,
            backend_type,
            self.device,
            expected_backend=backend,
        ) if unload else None

        if unload:
            # If it was cached, cached_backend is the same object. If caching was
            # disabled, cached_backend is None and this wrapper still owns it.
            (cached_backend or backend).close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _log_cuda_memory(f"explicit unload of {self.repo}")
            return

        # If caching is disabled, no global owner remains after wrapper close.
        if MAX_CACHED_MODELS == 0:
            backend.close()

    def unload(self) -> None:
        """Convenience method that removes the backend from cache and closes it."""
        self.close(unload=True)

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close(unload=False)
