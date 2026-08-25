"""
HTR Service Module
==================
High-level service orchestrating the complete HTR pipeline.
Manages preprocessing (via external API), inference, storage, and database persistence.
"""
import os
import io
import logging
import hashlib
import asyncio
from typing import Tuple, Optional, Dict, Any, Union
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel

from .core import HTRStandaloneProcessor
from .processing import crop_line_with_polygon
from .models import LineResult
from .database import AsyncArchXAIDatabaseHandler
from .storage import MinIOStorageHandler
from .config import (
    PREPROCESSING_ENABLED,
    PREPROCESS_URL,
    PREPROCESS_TIMEOUT,
    PREPROCESSING_METHOD,
    DEBUG_MODE,
    CONFIDENCE_RETRY_THRESHOLD,
    IMAGE_ENHANCE_URL,
    IMAGE_ENHANCE_TIMEOUT,
)
from .exceptions import HTRCoreError

logger = logging.getLogger("htr_core.service")


# =============================================================================
# PREPROCESSING (External API Only)
# =============================================================================

def _preprocess_image_api(image: Image.Image) -> Tuple[Image.Image, Optional[str]]:
    """
    Preprocess image using the external image-enhance microservice API.
    This is the Single Source of Truth for image preprocessing.
    Available methods: denoise, denoise_strong, stretch, none
    """
    try:
        import base64

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        with httpx.Client(timeout=PREPROCESS_TIMEOUT) as client:
            response = client.post(
                PREPROCESS_URL,
                json={
                    "image_base64": image_base64,
                    "method": PREPROCESSING_METHOD,
                    "return_base64": True
                }
            )
            response.raise_for_status()

            result = response.json()
            preprocessed_base64 = result["preprocessed_base64"]
            method_used = result["method_used"]

            preprocessed_bytes = base64.b64decode(preprocessed_base64)
            preprocessed_image = Image.open(io.BytesIO(preprocessed_bytes))

            if DEBUG_MODE:
                logger.info(
                    f"Preprocessing | Method: {method_used} | "
                    f"Original: {result['original_size_bytes']}B -> "
                    f"Preprocessed: {result['preprocessed_size_bytes']}B"
                )

            return preprocessed_image, method_used

    except httpx.TimeoutException:
        logger.warning(f"Preprocessing API timeout ({PREPROCESS_TIMEOUT}s), using original image")
        return image, None
    except httpx.HTTPStatusError as e:
        logger.warning(f"Preprocessing API error ({e.response.status_code}), using original image")
        return image, None
    except Exception as e:
        logger.warning(f"Preprocessing API unavailable ({e}), using original image")
        return image, None


# =============================================================================
# HTR SERVICE CLASS
# =============================================================================

class HTRService:
    """
    High-level service orchestrating the complete HTR pipeline.

    Pipeline steps:
    1. Load image → 2. Preprocess (external API) → 3. Detect regions + lines (RF-DETR)
    → 4. Recognize lines (TrOCR) → 5. Language detection → 6. Visualize
    → 7. Store to MinIO → 8. Persist to PostgreSQL
    """

    def __init__(
        self,
        language: str,
        device: Optional[str] = None,
        mode: str = "Balanced"
    ):
        self.language = language
        self.device = device
        self.mode = mode

        self.processor = HTRStandaloneProcessor(
            language=language,
            device=device,
            mode=mode
        )

        self.db = AsyncArchXAIDatabaseHandler()
        self.storage = MinIOStorageHandler()
        self._inference_lock = asyncio.Lock()

        self.langdetect_url = os.getenv(
            "LANGDETECT_ENDPOINT",
            "http://langdetect-archxai/detectlanguage"
        )

        self._http_client: Optional[httpx.AsyncClient] = None

        logger.info(
            f"HTR Service initialized | Language: {language} | Mode: {mode} | "
            f"Preprocessing: {PREPROCESSING_ENABLED} ({PREPROCESSING_METHOD})"
        )

    async def start(self) -> None:
        """Initialize async resources and connections."""
        try:
            await self.db.connect()
            self.storage.ensure_bucket()

            self._http_client = httpx.AsyncClient(
                timeout=10.0,
                limits=httpx.Limits(max_keepalive_connections=5, max_connections=10)
            )

            orphans = await self.db.purge_orphaned_documents()
            if orphans > 0:
                logger.info(f"Cleanup: Removed {orphans} orphaned documents.")

            logger.info("HTR Service started")

        except Exception as e:
            logger.error(f"Failed to start HTR Service: {e}")
            raise HTRCoreError(f"Service initialization failed: {e}")

    async def stop(self) -> None:
        """Clean up async resources and connections."""
        if self.db.is_available:
            await self.db.disconnect()

        if self._http_client:
            await self._http_client.aclose()

        logger.info("HTR Service stopped.")

    async def _detect_language(self, text: str) -> Dict[str, float]:
        """Detect language of recognized text using external service."""
        if not text or not text.strip():
            return {}

        try:
            response = await self._http_client.post(
                self.langdetect_url,
                json={"text": text},
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
            detections = response.json()

            if isinstance(detections, dict):
                return detections
            elif isinstance(detections, list):
                return {
                    item.get("language_code", "unknown"): item.get("confidence", 0.0)
                    for item in detections
                }
            return {}

        except Exception as e:
            logger.error(f"Language detection failed: {e}")
            return {}

    def _get_image_metadata(self, image_input: Union[str, Path, bytes, Image.Image]) -> Dict[str, Any]:
        """Extract metadata from image input."""
        metadata = {}

        try:
            if isinstance(image_input, Image.Image):
                img = image_input
            elif isinstance(image_input, (str, Path)):
                img = Image.open(image_input)
            elif isinstance(image_input, bytes):
                img = Image.open(io.BytesIO(image_input))
            else:
                return metadata

            metadata["width"] = img.width
            metadata["height"] = img.height
            metadata["format"] = img.format or "UNKNOWN"

        except Exception as e:
            logger.warning(f"Failed to extract image metadata: {e}")

        return metadata

    @staticmethod
    def calculate_sha256(data: bytes) -> str:
        """Calculate SHA256 hash of data."""
        return hashlib.sha256(data).hexdigest()

    async def process_image(
        self,
        image_input: Union[str, Path, bytes, Image.Image],
        doc_type: str = "Historical_Manuscript",
        alternative: bool = False,
        merge_lines: bool = True
    ) -> Dict[str, Any]:
        """
        Process a document image through the complete HTR pipeline.

        Pipeline steps:
        1. Load image → 2. Preprocess (external API) → 3. Detect regions + lines (RF-DETR)
        → 4. Recognize lines (TrOCR) → 5. Language detection → 6. Visualize
        → 7. Store images in MinIO → 8. Persist results to PostgreSQL
        """
        async with self._inference_lock:
            return await self._process_image_internal(
                image_input=image_input,
                doc_type=doc_type,
                alternative=alternative,
                merge_lines=merge_lines
            )

    async def _process_image_internal(
        self,
        image_input: Union[str, Path, bytes, Image.Image],
        doc_type: str,
        alternative: bool,
        merge_lines: bool
    ) -> Dict[str, Any]:
        """Internal image processing implementation. See process_image() for docs."""
        doc_id = None
        pic_id = None
        text_id = None

        try:
            # Step 1: Load image
            img, file_hash = self._prepare_input(image_input)
            img_metadata = self._get_image_metadata(img)

            if DEBUG_MODE:
                logger.info(f"Image metadata: {img_metadata}")

            # Step 2: Preprocessing via external API
            preprocessing_method_used = None
            img_to_process = img

            if PREPROCESSING_ENABLED:
                img_to_process, preprocessing_method_used = _preprocess_image_api(img)

                if DEBUG_MODE and preprocessing_method_used:
                    arr = np.array(img_to_process)
                    logger.info(
                        f"Preprocessed - size: {img_to_process.size}, "
                        f"min: {arr.min()}, max: {arr.max()}, mean: {arr.mean():.2f}"
                    )

            # Step 3: Initialize document in DB
            await self.db.update_status(None, "Processing", stage="DatabaseInit")

            doc_id, pic_id = await self.db.initialize_document(
                doc_type=doc_type,
                storage_key=f"original/{file_hash}.png",
                file_hash=file_hash,
                archive_origin="htr-core",
                collection_type=doc_type,
                file_size_bytes=None,
                image_width=img.width,
                image_height=img.height,
                mime_type="image/png",
                force_new_picture=alternative
            )

            if DEBUG_MODE:
                logger.info(f"Initialized doc={doc_id}, pic={pic_id}")

            # Step 4: HTR Inference — returns (lines, avg_conf, timing_dict)
            #         timing_dict contains 'regions' (region count) and 'lines' (line count)
            logger.info(f"Processing image | Hash: {file_hash[:16]}... | Mode: {self.mode}")

            lines, avg_conf, timing_info = self.processor.process(
                img_to_process,
                merge_lines=merge_lines
            )

            # Step 5: Build full text from recognized lines
            full_text = "\n".join([line.text for line in lines if line.text.strip()])

            # Step 6: Language detection
            detected_languages = await self._detect_language(full_text)
            detected_language_code = (
                max(detected_languages, key=detected_languages.get)
                if detected_languages else None
            )

            # Step 7: Generate visualization (regions drawn from timing_info via
            # segmenter directly if needed; currently draws lines only)
            vis_img = self.processor.generate_visualization(img, lines)

            # Step 8: MinIO storage
            storage_key = None
            try:
                storage_key = self.storage.upload_image(img, file_hash)
                logger.info(f"Original image stored: {storage_key}")
            except Exception as e:
                logger.error(f"Original image upload failed: {e}")

            preprocessed_storage_key = None
            if preprocessing_method_used:
                try:
                    preprocessed_hash = f"{file_hash}_preprocessed"
                    preprocessed_storage_key = self.storage.upload_image(img_to_process, preprocessed_hash)
                    logger.info(f"Preprocessed image stored: {preprocessed_storage_key}")
                except Exception as e:
                    logger.error(f"Preprocessed image upload failed: {e}")

            boxed_storage_key = None
            try:
                boxed_hash = f"{file_hash}_boxed"
                boxed_storage_key = self.storage.upload_image(vis_img, boxed_hash)
                logger.info(f"Visualization stored: {boxed_storage_key}")
            except Exception as e:
                logger.error(f"Visualization upload failed: {e}")

            if boxed_storage_key and pic_id:
                await self.db.update_boxed_image_path(pic_id, boxed_storage_key)

            # Step 9: Persist to PostgreSQL
            try:
                await self.db.update_status(doc_id, "Processing", stage="Persistence")

                model_meta = self.processor.get_model_metadata()
                model_version = model_meta.get("model_id", "unknown")[:200]

                text_id = await self.db.save_htr_results(
                    doc_id=doc_id,
                    pic_id=pic_id,
                    lines=lines,
                    user_chosen_language=self.language.lower(),
                    detected_language_code=detected_language_code,
                    model_ver=model_version,
                    confidence_score=avg_conf,
                    model_details=model_meta,
                    text_origin="HTR",
                    inference_mode=self.mode
                )

                if detected_languages:
                    await self.db.save_detected_languages(text_id, detected_languages)

                await self.db.update_status(doc_id, "Completed", stage="Finished", text_id=text_id)
                logger.info(f"HTR: Persistence complete for doc {doc_id}, text_id={text_id}")

            except Exception as e:
                logger.error(f"Persistence failed: {e}")
                if doc_id and self.db.is_available:
                    await self.db.update_status(doc_id, "Failed", stage="Persistence", error=str(e))
                raise

            # Step 10: Build response
            regions_count = timing_info.get("regions", 0)

            metrics = {
                "total_time_sec": timing_info.get("total_time", 0),
                "detection_time_sec": timing_info.get("det_time", 0),
                "recognition_time_sec": timing_info.get("rec_time", 0),
                "regions_detected": regions_count,
                "lines_detected": len(lines),
                "lines_with_text": len([l for l in lines if l.text.strip()]),
                "detections": timing_info.get("detections", 0),
            }

            # Diagnostic summary
            if DEBUG_MODE:
                logger.info("=" * 60)
                logger.info("PROCESSING SUMMARY")
                logger.info(f"  Status: {'SUCCESS' if text_id else 'FAILED'}")
                logger.info(f"  Doc ID: {doc_id} | Picture ID: {pic_id} | Text ID: {text_id}")
                logger.info(f"  Regions: {regions_count} | Lines: {len(lines)}")
                logger.info(f"  Avg confidence: {avg_conf:.4f}")
                logger.info(f"  Storage key: {storage_key}")
                logger.info(f"  Boxed image storage key: {boxed_storage_key}")
                logger.info("=" * 60)

            return {
                "status": "success" if text_id else "failed",
                "text": full_text,
                "confidence": avg_conf,
                "hash": file_hash,
                "storage_key": storage_key,
                "preprocessed_storage_key": preprocessed_storage_key,
                "boxed_image_key": boxed_storage_key,
                "doc_id": doc_id,
                "text_id": text_id,
                "regions_detected": regions_count,
                "lines": [l.model_dump() for l in lines],
                "metrics": metrics,
                "model_version": model_version,
                "language": self.language,
                "inference_mode": self.mode,
                "merge_lines": merge_lines,
                "preprocessing_enabled": PREPROCESSING_ENABLED,
                "preprocessing_method": preprocessing_method_used,
                "detected_languages": detected_languages,
                "detected_language_code": detected_language_code,
                "image_metadata": img_metadata
            }

        except Exception as e:
            logger.exception(f"Processing failed: {e}")

            if doc_id and self.db.is_available:
                await self.db.update_status(doc_id, "Failed", stage="Processing", error=str(e))

            return {
                "status": "failed",
                "error": str(e),
                "document_id": doc_id,
                "picture_id": pic_id,
                "text_id": text_id
            }

    def _prepare_input(
        self,
        input_data: Union[str, Path, bytes, Image.Image]
    ) -> Tuple[Image.Image, str]:
        """
        Prepare image input and calculate SHA256 hash.
        Returns: Tuple of (PIL Image, SHA256 hash)
        """
        hash_func = self.calculate_sha256

        if isinstance(input_data, Image.Image):
            img = ImageOps.exif_transpose(input_data).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format='JPEG')

            if DEBUG_MODE:
                arr = np.array(img)
                logger.info(
                    f"Input image - size: {img.size}, "
                    f"min: {arr.min()}, max: {arr.max()}, mean: {arr.mean():.2f}"
                )

            return img, hash_func(buf.getvalue())

        if isinstance(input_data, bytes):
            img = Image.open(io.BytesIO(input_data))
            img = ImageOps.exif_transpose(img).convert("RGB")
            return img, hash_func(input_data)

        path = Path(input_data)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")

        with open(path, "rb") as f:
            file_bytes = f.read()

        img = Image.open(path)
        img = ImageOps.exif_transpose(img).convert("RGB")
        return img, hash_func(file_bytes)