from __future__ import annotations

import asyncio
import gc
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import onnxruntime as ort
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from huggingface_hub import snapshot_download
from optimum.onnxruntime import ORTModelForVision2Seq
from PIL import Image, UnidentifiedImageError
from transformers import TrOCRProcessor

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("cyrillic-recognition")

# Pre-load CUDA libraries for ONNX Runtime GPU support
# This must happen before any onnxruntime operations
try:
    import onnxruntime as ort
    try:
        ort.preload_dlls(directory="")
        logger.info("Preloaded CUDA and cuDNN libraries from NVIDIA packages")
    except AttributeError:
        logger.warning(
            "onnxruntime.preload_dlls() is unavailable in ONNX Runtime %s",
            ort.__version__,
        )
    except Exception as exc:
        logger.warning("Could not preload ONNX Runtime CUDA libraries: %s", exc)
    
    logger.info(
        "Available ONNX Runtime providers after preload: %s",
        ort.get_available_providers(),
    )
except ImportError:
    logger.warning("onnxruntime not available at import time")


MODEL_ID = os.getenv(
    "MODEL_ID",
    "Kansallisarkisto/cyrillic-large-handwritten-onnx",
)
MODEL_REVISION = os.getenv("MODEL_REVISION", "main")
REQUESTED_PROVIDER = os.getenv(
    "EXECUTION_PROVIDER",
    "CUDAExecutionProvider",
)
BATCH_SIZE = max(1, int(os.getenv("BATCH_SIZE", "4")))
MAX_NEW_TOKENS = max(1, int(os.getenv("MAX_NEW_TOKENS", "128")))
NUM_BEAMS = max(1, int(os.getenv("NUM_BEAMS", "1")))
MAX_FILES_PER_REQUEST = max(1, int(os.getenv("MAX_FILES_PER_REQUEST", "500")))
MAX_FILE_BYTES = max(
    1,
    int(os.getenv("MAX_FILE_BYTES", str(20 * 1024 * 1024))),
)

# 0 means unload immediately after every request. A positive value keeps the
# model loaded for that many idle seconds. For example, 180 keeps it for three
# minutes after the most recent completed inference.
MODEL_IDLE_TIMEOUT = max(
    0.0,
    float(os.getenv("MODEL_IDLE_TIMEOUT", "0")),
)
MODEL_REAPER_INTERVAL = max(
    1.0,
    float(os.getenv("MODEL_REAPER_INTERVAL", "15")),
)


class TrOCRProcessorCustom(TrOCRProcessor):
    """Processor compatibility class used by the KA model."""

    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.current_processor = self.image_processor
        self.chat_template = None


class CyrillicRecognitionEngine:
    """Lazy-loaded recognizer for already cropped text-line images."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        requested_provider: str,
        batch_size: int,
        max_new_tokens: int,
        num_beams: int,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.requested_provider = requested_provider
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams

        self.model_path: str | None = None
        self.provider: str | None = None
        self.processor: TrOCRProcessorCustom | None = None
        self.model: ORTModelForVision2Seq | None = None
        self.last_used_monotonic: float | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.processor is not None

    def load(self) -> None:
        """Load the model only when a recognition request requires it."""
        if self.is_loaded:
            self.last_used_monotonic = time.monotonic()
            return

        logger.info("Lazy-loading model snapshot: %s", self.model_id)
        model_path = snapshot_download(
            repo_id=self.model_id,
            revision=self.revision,
        )
        provider = self._select_provider(self.requested_provider)

        logger.info(
            "Available ONNX Runtime providers: %s",
            ort.get_available_providers(),
        )
        logger.info("Selected ONNX Runtime provider: %s", provider)

        processor: TrOCRProcessorCustom | None = None
        model: ORTModelForVision2Seq | None = None

        try:
            processor = TrOCRProcessorCustom.from_pretrained(model_path)

            session_options = ort.SessionOptions()
            session_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            )

            model = ORTModelForVision2Seq.from_pretrained(
                model_path,
                provider=provider,
                session_options=session_options,
                use_cache=False,
                use_merged=False,
            )
            model.is_remote_code = lambda: False
        except Exception:
            # Do not retain a partially initialized model after a failed load.
            del model, processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise

        self.model_path = model_path
        self.provider = provider
        self.processor = processor
        self.model = model
        self.last_used_monotonic = time.monotonic()
        logger.info("Cyrillic recognition engine is ready")

    def unload(self, reason: str) -> None:
        """Destroy model/session references so ONNX Runtime can release VRAM."""
        if not self.is_loaded:
            return

        logger.info("Unloading Cyrillic model: %s", reason)

        model = self.model
        processor = self.processor

        self.model = None
        self.processor = None
        self.provider = None
        self.last_used_monotonic = None

        # ORTModelForVision2Seq owns multiple InferenceSession instances. There
        # is no public close() method, so releasing the complete model object
        # and collecting it is the supported Python lifecycle boundary.
        del model, processor
        gc.collect()

        # This only clears allocations owned by PyTorch. It does not release
        # ONNX Runtime allocations, but it cleans temporary Torch tensors used
        # for preprocessing, generated sequences, and confidence calculation.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Cyrillic model unloaded")

    @staticmethod
    def _select_provider(requested_provider: str) -> str:
        available = ort.get_available_providers()
         # Handle "auto" - prefer CUDA if available, otherwise CPU
        if requested_provider.lower() == "auto":
            if "CUDAExecutionProvider" in available:
                logger.info("Auto-selected CUDAExecutionProvider")
                return "CUDAExecutionProvider"
            elif "TensorrtExecutionProvider" in available:
                logger.info("Auto-selected TensorrtExecutionProvider")
                return "TensorrtExecutionProvider"
            else:
                logger.info("Auto-selected CPUExecutionProvider (no GPU providers available)")
                return "CPUExecutionProvider"

        if requested_provider in available:
            return requested_provider

        if "CPUExecutionProvider" in available:
            logger.warning(
                "Requested provider %s is unavailable; falling back to "
                "CPUExecutionProvider",
                requested_provider,
            )
            return "CPUExecutionProvider"

        raise RuntimeError(
            "Neither the requested provider nor CPUExecutionProvider is "
            f"available. Available providers: {available}"
        )

    def recognize(self, images: Sequence[Image.Image]) -> list[dict[str, Any]]:
        if self.processor is None or self.model is None:
            raise RuntimeError("Recognition engine has not been loaded")

        output: list[dict[str, Any]] = []

        try:
            for start in range(0, len(images), self.batch_size):
                batch = [
                    image.convert("RGB")
                    for image in images[start : start + self.batch_size]
                ]

                pixel_values = None
                generation = None
                texts = None
                confidences = None

                try:
                    pixel_values = self.processor(
                        batch,
                        return_tensors="pt",
                    ).pixel_values

                    with torch.inference_mode():
                        generation = self.model.generate(
                            pixel_values,
                            max_new_tokens=self.max_new_tokens,
                            num_beams=self.num_beams,
                            do_sample=False,
                            return_dict_in_generate=True,
                            output_scores=True,
                            use_cache=False,
                        )

                        texts = self.processor.batch_decode(
                            generation.sequences,
                            skip_special_tokens=True,
                        )
                        confidences = self._calculate_confidences(
                            generation.sequences,
                            generation.scores,
                        )

                    for text, confidence in zip(texts, confidences):
                        output.append(
                            {
                                "text": text.strip(),
                                "confidence": confidence,
                            }
                        )
                finally:
                    del confidences, texts, generation, pixel_values, batch

            return output
        finally:
            self.last_used_monotonic = time.monotonic()

    def _calculate_confidences(
        self,
        sequences: torch.Tensor,
        scores: tuple[torch.Tensor, ...],
    ) -> list[float]:
        if self.model is None:
            raise RuntimeError("Recognition engine has not been loaded")

        batch_size = sequences.shape[0]
        token_probabilities: list[list[float]] = [
            [] for _ in range(batch_size)
        ]
        special_ids = {
            token_id
            for token_id in (
                self.model.config.eos_token_id,
                self.model.config.pad_token_id,
            )
            if token_id is not None
        }

        for step, logits in enumerate(scores):
            probabilities = torch.softmax(logits.float(), dim=-1)
            sequence_position = step + 1

            if sequence_position >= sequences.shape[1]:
                break

            token_ids = sequences[:, sequence_position]

            for batch_index, token_id in enumerate(token_ids):
                token_value = int(token_id.item())
                if token_value in special_ids:
                    continue

                probability = probabilities[batch_index, token_value]
                token_probabilities[batch_index].append(
                    float(probability.item())
                )

            del probabilities

        return [
            sum(values) / len(values) if values else 0.0
            for values in token_probabilities
        ]

    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "backend": "optimum-onnxruntime",
            "architecture": "VisionEncoderDecoder-DINOv2",
            "format": "ONNX",
            "requested_provider": self.requested_provider,
            "provider": self.provider,
            "model_loaded": self.is_loaded,
            "batch_size": self.batch_size,
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
            "idle_timeout_seconds": MODEL_IDLE_TIMEOUT,
            "transcription_policy": "normalized",
        }


engine = CyrillicRecognitionEngine(
    model_id=MODEL_ID,
    revision=MODEL_REVISION,
    requested_provider=REQUESTED_PROVIDER,
    batch_size=BATCH_SIZE,
    max_new_tokens=MAX_NEW_TOKENS,
    num_beams=NUM_BEAMS,
)

# This lock covers loading, inference, and unloading. Consequently, the reaper
# can never unload the model while a request is using its ORT sessions.
inference_lock = asyncio.Lock()


async def idle_model_reaper() -> None:
    """Unload the model after the configured idle timeout."""
    if MODEL_IDLE_TIMEOUT <= 0:
        return

    logger.info(
        "Cyrillic idle reaper enabled | timeout=%.1fs | interval=%.1fs",
        MODEL_IDLE_TIMEOUT,
        MODEL_REAPER_INTERVAL,
    )

    try:
        while True:
            await asyncio.sleep(MODEL_REAPER_INTERVAL)

            async with inference_lock:
                if not engine.is_loaded or engine.last_used_monotonic is None:
                    continue

                idle_seconds = time.monotonic() - engine.last_used_monotonic
                if idle_seconds >= MODEL_IDLE_TIMEOUT:
                    await asyncio.to_thread(
                        engine.unload,
                        f"idle for {idle_seconds:.1f} seconds",
                    )
    except asyncio.CancelledError:
        logger.info("Cyrillic idle reaper stopped")
        raise


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Deliberately do not load the model at application startup.
    logger.info(
        "Cyrillic API started without loading the model | idle_timeout=%.1fs",
        MODEL_IDLE_TIMEOUT,
    )

    reaper_task: asyncio.Task | None = None
    if MODEL_IDLE_TIMEOUT > 0:
        reaper_task = asyncio.create_task(idle_model_reaper())

    try:
        yield
    finally:
        if reaper_task is not None:
            reaper_task.cancel()
            try:
                await reaper_task
            except asyncio.CancelledError:
                pass

        async with inference_lock:
            await asyncio.to_thread(engine.unload, "application shutdown")


app = FastAPI(
    title="ArchXAI Cyrillic Line Recognition API",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, Any]:
    # The API is healthy even when the lazy-loaded model is absent.
    return {
        "status": "ready",
        **engine.metadata(),
    }


@app.get("/metadata")
async def metadata() -> dict[str, Any]:
    return engine.metadata()


@app.post("/recognize-lines")
async def recognize_lines(
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No line images supplied")

    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Too many files. Maximum is {MAX_FILES_PER_REQUEST} "
                "line images per request"
            ),
        )

    images: list[Image.Image] = []

    for index, upload in enumerate(files):
        raw = await upload.read()

        if not raw:
            raise HTTPException(
                status_code=400,
                detail=f"Line image {index} is empty",
            )

        if len(raw) > MAX_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Line image {index} exceeds the maximum size of "
                    f"{MAX_FILE_BYTES} bytes"
                ),
            )

        try:
            with Image.open(io.BytesIO(raw)) as opened:
                opened.load()
                images.append(opened.convert("RGB"))
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Line image {index} is invalid: {exc}",
            ) from exc

    try:
        async with inference_lock:
            # Lazy load only when the first Russian request arrives.
            await asyncio.to_thread(engine.load)

            try:
                predictions = await asyncio.to_thread(
                    engine.recognize,
                    images,
                )
            finally:
                # Default MODEL_IDLE_TIMEOUT=0 means no model caching at all.
                # For example, setting it to 180 keeps the model loaded for up
                # to three idle minutes, after which the reaper unloads it.
                if MODEL_IDLE_TIMEOUT <= 0:
                    await asyncio.to_thread(
                        engine.unload,
                        "immediate post-request unload",
                    )
    except Exception as exc:
        logger.exception("Cyrillic line recognition failed")
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {exc}",
        ) from exc
    finally:
        for image in images:
            image.close()

    if len(predictions) != len(images):
        raise HTTPException(
            status_code=500,
            detail=(
                "Recognition result count does not match the number of "
                "submitted line images"
            ),
        )

    return {
        "model": engine.metadata(),
        "results": [
            {
                "index": index,
                "text": prediction["text"],
                "confidence": prediction["confidence"],
                "error": None,
            }
            for index, prediction in enumerate(predictions)
        ],
    }
