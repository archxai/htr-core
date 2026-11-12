from __future__ import annotations

import asyncio
import io
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import onnxruntime as ort
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from huggingface_hub import snapshot_download
from PIL import Image, UnidentifiedImageError
from transformers import TrOCRProcessor
from optimum.onnxruntime import ORTModelForVision2Seq

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("cyrillic-recognition")

MODEL_ID = os.getenv(
    "MODEL_ID",
    "Kansallisarkisto/cyrillic-large-handwritten-onnx",
)
MODEL_REVISION = os.getenv("MODEL_REVISION", "main")
REQUESTED_PROVIDER = os.getenv("EXECUTION_PROVIDER", "auto")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "10"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "128"))
NUM_BEAMS = int(os.getenv("NUM_BEAMS", "1"))
MAX_FILES_PER_REQUEST = int(os.getenv("MAX_FILES_PER_REQUEST", "500"))
MAX_FILE_BYTES = int(os.getenv("MAX_FILE_BYTES", str(20 * 1024 * 1024)))


class TrOCRProcessorCustom(TrOCRProcessor):
    """Processor compatibility class used by the working KA demo."""

    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.current_processor = self.image_processor
        self.chat_template = None


class CyrillicRecognitionEngine:
    """Recognizes text from already cropped text-line images only."""

    def __init__(
        self,
        model_id: str,
        revision: str,
        requested_provider: str,
        batch_size: int,
        max_new_tokens: int,
        num_beams: int,
    ) -> None:
        if batch_size < 1:
            raise ValueError("BATCH_SIZE must be at least 1")
        if max_new_tokens < 1:
            raise ValueError("MAX_NEW_TOKENS must be at least 1")
        if num_beams < 1:
            raise ValueError("NUM_BEAMS must be at least 1")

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

    def load(self) -> None:
        logger.info("Downloading/loading model snapshot: %s", self.model_id)
        self.model_path = snapshot_download(
            repo_id=self.model_id,
            revision=self.revision,
        )

        self.provider = self._select_provider(self.requested_provider)
        logger.info(
            "Available ONNX Runtime providers: %s",
            ort.get_available_providers(),
        )
        logger.info("Selected ONNX Runtime provider: %s", self.provider)

        self.processor = TrOCRProcessorCustom.from_pretrained(
            self.model_path,
        )

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        )

        self.model = ORTModelForVision2Seq.from_pretrained(
            self.model_path,
            provider=self.provider,
            session_options=session_options,
            use_cache=False,
            use_merged=False,
        )

        # Compatibility fix copied from the working KA demo implementation.
        self.model.is_remote_code = lambda: False

        logger.info("Cyrillic recognition engine is ready")

    @staticmethod
    def _select_provider(requested_provider: str) -> str:
        available = ort.get_available_providers()
        logger.info("Available ONNX Runtime providers: %s", available)

        # --- explicit overrides ---
        override = requested_provider.strip().lower()

        if override in ("cpu", "force-cpu", "forcecpu"):
            if "CPUExecutionProvider" not in available:
                raise RuntimeError("CPUExecutionProvider not available")
            logger.info("Provider forced to CPU via EXECUTION_PROVIDER")
            return "CPUExecutionProvider"

        if override in ("cuda", "gpu", "nvidia", "force-gpu", "forcegpu"):
            for gpu_prov in ("CUDAExecutionProvider", "ROCmExecutionProvider", "DirectMLExecutionProvider"):
                if gpu_prov in available:
                    logger.info("Provider forced to %s via EXECUTION_PROVIDER", gpu_prov)
                    return gpu_prov
            raise RuntimeError("Requested GPU provider unavailable")

        # --- auto-detect (default) ---
        # Prefer a GPU provider if one exists, otherwise CPU.
        for gpu_prov in ("CUDAExecutionProvider", "ROCmExecutionProvider", "DirectMLExecutionProvider"):
            if gpu_prov in available:
                logger.info("GPU provider %s detected; using GPU (VRAM)", gpu_prov)
                return gpu_prov

        if "CPUExecutionProvider" in available:
            logger.info("No GPU provider found; using CPUExecutionProvider")
            return "CPUExecutionProvider"

        raise RuntimeError(f"No usable ONNX Runtime provider available. Available: {available}")

    def recognize(self, images: Sequence[Image.Image]) -> list[dict[str, Any]]:
        if self.processor is None or self.model is None:
            raise RuntimeError("Recognition engine has not been loaded")

        output: list[dict[str, Any]] = []

        for start in range(0, len(images), self.batch_size):
            batch = [
                image.convert("RGB")
                for image in images[start : start + self.batch_size]
            ]

            # The model's preprocessor_config defines the required image size.
            pixel_values = self.processor(
                batch,
                return_tensors="pt",
            ).pixel_values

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

        return output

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

                probability = probabilities[
                    batch_index,
                    token_value,
                ]
                token_probabilities[batch_index].append(
                    float(probability.item())
                )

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
            "batch_size": self.batch_size,
            "max_new_tokens": self.max_new_tokens,
            "num_beams": self.num_beams,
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
inference_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(engine.load)
    yield


app = FastAPI(
    title="ArchXAI Cyrillic Line Recognition API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, Any]:
    ready = engine.model is not None and engine.processor is not None
    return {
        "status": "ready" if ready else "not_ready",
        "model_loaded": ready,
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
            predictions = await asyncio.to_thread(
                engine.recognize,
                images,
            )
    except Exception as exc:
        logger.exception("Cyrillic line recognition failed")
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {exc}",
        ) from exc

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