# htr_core/service.py
"""
HTR Service - Pipeline Orchestrator
====================================

image -> metadata -> preprocessing (image-enhance) -> storage + DB records
      -> nafrec (detection, script classification, recognition, reading order)
      -> language detection (langdetect) -> DB results -> boxed image
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import httpx
from PIL import Image

from .config import (CYRILLIC_OPTIONAL, INFERENCE_MODES, TMP_DIR, cyrillic_support,
                     engine_mode, get_language_config)
from .database import AsyncArchXAIDatabaseHandler
from .engine import EngineRegistry, build_page_result
from .exceptions import HTRCoreError
from .image_metadata import extract_metadata_from_bytes, sanitize_for_json
from .models import PageResult
from .storage import MinIOStorageHandler
from .visualization import generate_visualization

logger = logging.getLogger(__name__)

PREPROCESSING_VERSION = "1.0"


class HTRService:
    """
    High-level HTR service. One instance serves all languages and inference
    modes; nafrec engines are started on demand by the EngineRegistry.
    """

    def __init__(self, registry: Optional[EngineRegistry] = None):
        self.registry = registry or EngineRegistry()
        self.db = AsyncArchXAIDatabaseHandler()
        self.storage = MinIOStorageHandler()
        self.http: Optional[httpx.AsyncClient] = None

        self.langdetect_url = os.getenv('LANGDETECT_ENDPOINT', 'http://langdetect-archxai/detectlanguage')
        self.preprocess_url = os.getenv('PREPROCESS_URL', 'http://image-enhance-archxai/preprocess')
        self.preprocessing_method = os.getenv('PREPROCESSING_METHOD', 'auto')
        self.preprocess_timeout = float(os.getenv('PREPROCESS_TIMEOUT', '30'))

    async def start(self) -> None:
        """Initialize connections and resources."""
        await self.db.connect()
        self.storage.ensure_bucket()
        self.http = httpx.AsyncClient(timeout=60.0)
        logger.info("HTR service started")

    async def stop(self) -> None:
        """Cleanup resources (also stops all nafrec workers)."""
        if self.http:
            await self.http.aclose()
            self.http = None
        await self.db.disconnect()
        await self.registry.close_all()
        logger.info("HTR service stopped")

    @staticmethod
    def calculate_sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    # ------------------------------------------------------------------
    # External services
    # ------------------------------------------------------------------

    async def _preprocess(self, img: Image.Image) -> Tuple[Image.Image, str]:
        """Preprocess image using the image-enhance service ("none" = not preprocessed)."""
        if not self.http or self.preprocessing_method == "none":
            return img, "none"
        try:
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=95)
            image_b64 = base64.b64encode(buffer.getvalue()).decode()

            response = await self.http.post(
                self.preprocess_url,
                json={"image_base64": image_b64, "method": self.preprocessing_method},
                timeout=self.preprocess_timeout,
            )
            response.raise_for_status()
            result = response.json()
            method_used = result.get("method_used", self.preprocessing_method)
            preprocessed_b64 = result.get("preprocessed_base64")
            if not preprocessed_b64 or method_used == "none":
                return img, "none"
            preprocessed = Image.open(io.BytesIO(base64.b64decode(preprocessed_b64))).convert("RGB")
            logger.info(f"Preprocessed image using method: {method_used}")
            return preprocessed, method_used
        except Exception as e:
            logger.warning(f"Preprocessing failed: {e}, using original image")
            return img, "none"

    async def _detect(self, text: str) -> Dict[str, float]:
        """Language detection via the langdetect (fastText) service: {code: confidence}."""
        if not self.http or not text or not text.strip():
            return {}
        try:
            response = await self.http.post(self.langdetect_url, json={"text": text[:10000]}, timeout=30.0)
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict):
                logger.warning(f"Language detection returned non-dict: {type(result)}")
                return {}
            detections = {}
            for lang_code, confidence in result.items():
                if not isinstance(lang_code, str) or not lang_code.isalpha() or len(lang_code) > 10:
                    continue
                if isinstance(confidence, (int, float)) and 0 <= float(confidence) <= 1:
                    detections[lang_code] = float(confidence)
            return dict(sorted(detections.items(), key=lambda x: x[1], reverse=True))
        except Exception as e:
            logger.warning(f"Language detection failed: {e}")
            return {}

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    async def _run_nafrec(self, image: Image.Image, language: str, mode: str,
                          cyrillic: bool = False) -> PageResult:
        """Run nafrec on an image. nafrec reads images from disk, so a temporary PNG is written."""
        fd, path = tempfile.mkstemp(suffix=".png", prefix="htr_", dir=TMP_DIR)
        os.close(fd)
        try:
            await asyncio.to_thread(image.save, path, format="PNG", compress_level=1)
            # Paddle profiles share one engine for all modes (see config.engine_mode)
            async with self.registry.use(language, engine_mode(language, mode), cyrillic) as engine:
                result = await asyncio.to_thread(engine.process, path)
                return build_page_result(result, language=language, mode=mode, engine=engine,
                                         cyrillic=cyrillic)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    async def process_image(
        self,
        image_input: Union[str, Path, bytes, Image.Image],
        language: str = "finnish",
        mode: str = "Balanced",
        doc_type: str = "Historical_Manuscript",
        alternative: bool = False,
        merge_lines: bool = True,
        rerun: bool = False,
        original_filename: Optional[str] = None,
        cyrillic: bool = False,
    ) -> Dict[str, Any]:
        """
        Process a single image through the HTR pipeline.

        merge_lines is accepted for API compatibility only: nafrec always merges
        overlapping line detections (line_iou / line_overlap_threshold options).

        cyrillic: also detect Cyrillic lines (script classification + the shared
        cyrillic model). Only for latin profiles (cyrillic_support "optional").

        Logic for rerun + alternative:
        - rerun=True, alternative=False: DELETE old records first, then save new.
        - rerun=True, alternative=True:  KEEP old records (they become alternatives),
                                         then save new as an additional record.
        - rerun=False:                   Standard cache/inference logic (no deletion).
        """
        start_time = time.time()
        language = language.lower()
        lang_config = get_language_config(language)
        if mode not in INFERENCE_MODES:
            raise ValueError(f"Invalid mode {mode!r}, expected one of {INFERENCE_MODES}")
        if cyrillic and cyrillic_support(lang_config) != CYRILLIC_OPTIONAL:
            raise ValueError(f"Cyrillic detection can't be added to '{language}' "
                             f"(Cyrillic support: {cyrillic_support(lang_config)})")
        doc_id: Optional[int] = None

        try:
            # Original file bytes (for metadata), RGB image (for processing)
            if isinstance(image_input, (str, Path)):
                path = Path(image_input)
                original_filename = original_filename or path.name
                original_bytes = path.read_bytes()
            elif isinstance(image_input, bytes):
                original_bytes = image_input
            elif isinstance(image_input, Image.Image):
                buffer = io.BytesIO()
                image_input.save(buffer, format=image_input.format or "PNG")
                original_bytes = buffer.getvalue()
            else:
                raise ValueError(f"Unsupported image input type: {type(image_input)}")
            img = Image.open(io.BytesIO(original_bytes)).convert("RGB")

            # Hash of the stored (JPEG q95) image: unchanged from earlier htr-core
            # versions so that existing database entries are still found.
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=95)
            image_bytes = buffer.getvalue()
            file_hash = self.calculate_sha256(image_bytes)

            # Cache check: only if NOT a forced reprocess
            if not rerun and not alternative:
                existing_text = await self.db.get_transcription(file_hash)
                if existing_text:
                    logger.info(f"Cache hit for {file_hash}")
                    return {"status": "cached", "text": existing_text, "hash": file_hash,
                            "confidence": None, "cached": True}

            # ------------------------------------------------------------------
            # CRITICAL LOGIC FIX:
            # Only DELETE old records if 'rerun' is True AND 'alternative' is False.
            # If alternative=True, we PRESERVE the old records (they become "alternatives")
            # and simply add the new result as an additional record.
            # ------------------------------------------------------------------
            if rerun and not alternative:
                logger.info(
                    "Force re-process requested with alternative=False: "
                    f"Deleting old records for hash {file_hash}"
                )
                await self.db.clear_image_data(file_hash)
            elif rerun and alternative:
                logger.info(
                    "Force re-process requested with alternative=True: "
                    f"Preserving old records for hash {file_hash}"
                )
            # ------------------------------------------------------------------

            # Pictures_Metadata from the ORIGINAL file (format, EXIF, ...)
            metadata = extract_metadata_from_bytes(original_bytes, original_filename)

            preprocessed_img, preprocess_method = await self._preprocess(img)
            metadata["preprocessing_method"] = preprocess_method
            preprocessed_storage_key = None
            if preprocess_method != "none":
                metadata["preprocessed_at"] = datetime.now(timezone.utc)
                metadata["preprocessing_version"] = PREPROCESSING_VERSION
                pre_buffer = io.BytesIO()
                preprocessed_img.save(pre_buffer, format='JPEG', quality=95)
                preprocessed_storage_key = self.storage.upload_image(
                    pre_buffer.getvalue(), f"{file_hash}_preprocessed")
            metadata["preprocessed_image_path"] = preprocessed_storage_key
            inference_img = preprocessed_img if preprocess_method != "none" else img

            storage_key = self.storage.upload_image(image_bytes, file_hash)

            # force_new_picture=True ensures we REUSE existing picture/doc
            # when alternative=True (multiple transcriptions for same image)
            doc_id, pic_id = await self.db.initialize_document(
                doc_type=doc_type,
                storage_key=storage_key,
                file_hash=file_hash,
                archive_origin='htr-core',
                collection_type=doc_type,
                metadata=sanitize_for_json(metadata, preserve_datetime=True) or {},
                force_new_picture=alternative,
            )

            # nafrec: detection -> (script classification) -> recognition
            page = await self._run_nafrec(inference_img, language, mode, cyrillic)
            full_text = page.text

            # Language: fastText langdetect service (with confidences); nafrec's
            # own py3langid result (no confidence) is the fallback.
            lang_detections = await self._detect(full_text)
            detected_lang = next(iter(lang_detections), None) or page.language

            text_id = await self.db.save_htr_results(
                doc_id=doc_id,
                pic_id=pic_id,
                result=page,
                user_chosen_language=lang_config["db_language"],
                detected_language_code=detected_lang,
                text_origin="HTR",
                inference_mode=mode,
            )
            if lang_detections:
                await self.db.save_detected_languages(text_id, lang_detections, "fasttext")

            boxed_img = await asyncio.to_thread(
                generate_visualization, inference_img, page.lines, page.regions)
            boxed_key = self.storage.upload_boxed_image(boxed_img, file_hash)
            await self.db.update_boxed_image_path(pic_id, boxed_key)
            await self.db.update_status(doc_id, "Completed", "Finished", text_id=text_id)

            elapsed = (time.time() - start_time) * 1000
            logger.info(
                f"Processed {file_hash}: {len(page.lines)} lines, confidence={page.confidence}, "
                f"time={elapsed:.0f}ms, detected_lang={detected_lang}")

            return {
                "status": "success",
                "text": full_text,
                "confidence": page.confidence,
                "hash": file_hash,
                "storage_key": storage_key,
                "preprocessed_storage_key": preprocessed_storage_key,
                "boxed_image_key": boxed_key,
                "doc_id": doc_id,
                "text_id": text_id,
                "regions_detected": len(page.regions),
                "lines": [
                    {
                        "line_number": l.line_number,
                        "text": l.text,
                        "confidence": l.recognition_confidence,
                        "detection_confidence": l.detection_confidence,
                        "bbox": l.bbox,
                        "orientation": l.orientation,
                        "segment_id": l.segment_id,
                        "script": l.script,
                        "script_confidence": l.script_confidence,
                    }
                    for l in page.lines
                ],
                "model_version": page.model_version,
                "model_details": page.model_details,
                "language": language,
                "inference_mode": mode,
                "cyrillic_detection": cyrillic,
                "preprocessing_enabled": preprocess_method != "none",
                "preprocessing_method": preprocess_method,
                "detected_languages": lang_detections,
                "detected_language_code": detected_lang,
                "processing_time_ms": elapsed,
                "image_metadata": sanitize_for_json(metadata, preserve_datetime=False),
            }

        except Exception as e:
            logger.exception(f"HTR processing failed: {e}")
            if doc_id is not None:
                await self.db.update_status(doc_id, "Failed", "HTR_Inference", error=str(e)[:10000])
            raise HTRCoreError(f"HTR processing failed: {e}") from e