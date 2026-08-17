"""
HTR Service
===========
Handles image preprocessing, HTR inference, and persistence.
"""
import asyncio
import io
import logging
import os
from typing import Optional, Union, Dict, Any, Tuple, List
from pathlib import Path
from PIL import Image, ImageOps
import hashlib
import httpx

from .core import HTRStandaloneProcessor, LineResult, HTRInferenceError
from .database import AsyncArchXAIDatabaseHandler
from .storage import MinIOStorageHandler
from .exceptions import HTRCoreError

logger = logging.getLogger("htr_core.service")

# --- IMAGE PREPROCESSING CONFIG ---
PREPROCESSING_ENABLED = os.getenv("PREPROCESSING_ENABLED", "true").lower() == "true"
PREPROCESSING_METHOD = os.getenv("PREPROCESSING_METHOD", "denoise").lower()
PREPROCESS_URL = os.getenv("PREPROCESS_URL", "http://image-enhance-archxai/preprocess")
PREPROCESS_TIMEOUT = float(os.getenv("PREPROCESS_TIMEOUT", "30.0"))
DEBUG_MODE = os.getenv("DEBUG_LOGS", "false").lower() == "true"


def _preprocess_image_api(image: Image.Image) -> Tuple[Image.Image, Optional[str]]:
    """
    Preprocess image using the image-enhance microservice API.
    Returns preprocessed image and method used, or (original, None) if unavailable.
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
            
            logger.info(f"Preprocessing successful | Method: {method_used} | "
                       f"Original: {result['original_size_bytes']}B -> "
                       f"Preprocessed: {result['preprocessed_size_bytes']}B")
            
            return preprocessed_image, method_used
            
    except Exception as e:
        logger.warning(f"Preprocessing API unavailable ({e}), using original image")
        return image, None


class HTRService:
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

        logger.info(f"HTR Service initialized | Language: {language} | Mode: {mode} | "
                   f"Preprocessing: {PREPROCESSING_ENABLED} ({PREPROCESSING_METHOD}) | "
                   f"Debug: {DEBUG_MODE}")

    async def start(self) -> None:
        """Initialize database connection, storage, and cleanup orphaned documents."""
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
        """Close database connection and HTTP client."""
        if self.db.is_available:
            await self.db.disconnect()
        if self._http_client:
            await self._http_client.aclose()
        logger.info("HTR Service stopped.")

    async def _detect_language(self, text: str) -> Dict[str, float]:
        """Detect language with connection reuse."""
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

        if isinstance(image_input, Image.Image):
            metadata["width"] = image_input.width
            metadata["height"] = image_input.height
            metadata["mime_type"] = "image/jpeg"
            metadata["file_size_bytes"] = None

        elif isinstance(image_input, bytes):
            img = Image.open(io.BytesIO(image_input))
            metadata["width"] = img.width
            metadata["height"] = img.height
            metadata["mime_type"] = Image.MIME.get(img.format, "image/jpeg")
            metadata["file_size_bytes"] = len(image_input)

        elif isinstance(image_input, (str, Path)):
            path = Path(image_input)
            if path.exists():
                metadata["file_size_bytes"] = path.stat().st_size
                img = Image.open(path)
                metadata["width"] = img.width
                metadata["height"] = img.height
                metadata["mime_type"] = Image.MIME.get(img.format, "image/jpeg")

        return metadata

    async def process_image(
        self,
        image_input: Union[str, Path, bytes, Image.Image],
        doc_type: str = "Historical_Manuscript",
        rerun: bool = False,
        alternative: bool = False,
        mode: Optional[str] = None,
        archive_origin: Optional[str] = None,
        collection_type: Optional[str] = None,
        merge_lines: bool = True,
    ) -> Dict[str, Any]:
        """
        Process an image through the HTR pipeline.
        """
        if mode and mode != self.mode:
            logger.info(f"Updating inference mode: {self.mode} -> {mode}")
            self.mode = mode
            self.processor = HTRStandaloneProcessor(
                language=self.language,
                device=self.device,
                mode=self.mode
            )

        # === DIAGNOSTIC: Log input ===
        if DEBUG_MODE:
            logger.info("=" * 60)
            logger.info("HTR PROCESSING STARTED")
            logger.info(f"Input type: {type(image_input).__name__}")
        
        img_original, file_hash = self._prepare_input(image_input)
        
        if DEBUG_MODE:
            logger.info(f"File hash: {file_hash}")
            logger.info(f"Original image size: {img_original.size}")
        
        # Apply preprocessing via API (if enabled)
        img_processed = img_original
        preprocessing_method_used = None
        if PREPROCESSING_ENABLED:
            try:
                logger.info(f"Applying {PREPROCESSING_METHOD} preprocessing via API...")
                img_processed, preprocessing_method_used = _preprocess_image_api(img_original)
                if preprocessing_method_used:
                    logger.info(f"Preprocessing complete | Original: {img_original.size} | Processed: {img_processed.size}")
                    if DEBUG_MODE:
                        # Log pixel statistics to verify preprocessing
                        import numpy as np
                        orig_arr = np.array(img_original)
                        proc_arr = np.array(img_processed)
                        logger.info(f"ORIGINAL - min: {orig_arr.min()}, max: {orig_arr.max()}, mean: {orig_arr.mean():.2f}")
                        logger.info(f"PROCESSED - min: {proc_arr.min()}, max: {proc_arr.max()}, mean: {proc_arr.mean():.2f}")
                else:
                    logger.warning("Preprocessing API unavailable, using original image")
            except Exception as e:
                logger.warning(f"Preprocessing failed ({e}), using original image")
                img_processed = img_original
        
        model_meta = self.processor.get_model_metadata()
        model_version = model_meta.get("version_string", "unknown")

        logger.info(f"HTR Processing | Hash: {file_hash[:10]}... | Mode: {self.mode} | "
                   f"Preprocessing: {PREPROCESSING_ENABLED} ({preprocessing_method_used or 'N/A'}) | "
                   f"Merge: {merge_lines}")

        # Check cache
        if self.db.is_available and not rerun and not alternative:
            existing_text = await self.db.get_transcription(file_hash, text_origin="HTR")
            if existing_text:
                logger.info(f"Image {file_hash[:10]} already processed. Skipping.")
                return {"status": "skipped", "text": existing_text, "hash": file_hash}

        # Handle rerun
        if rerun and self.db.is_available:
            storage_key_to_delete = await self.db.clear_image_data(file_hash)
            if storage_key_to_delete:
                try:
                    self.storage.delete_image(storage_key_to_delete)
                except Exception as e:
                    logger.warning(f"Failed to delete old image: {e}")

        # Storage - Upload ORIGINAL image
        try:
            storage_key = self.storage.upload_image(image_input, file_hash)
            logger.info(f"Original image stored: {storage_key}")
        except Exception as e:
            logger.error(f"Storage upload failed: {e}")
            raise HTRCoreError(f"Failed to upload image: {e}")

        # Storage - Upload PREPROCESSED image
        preprocessed_storage_key = None
        if PREPROCESSING_ENABLED and preprocessing_method_used:
            try:
                preprocessed_file_hash = f"{file_hash}_preprocessed"
                preprocessed_storage_key = self.storage.upload_image(img_processed, preprocessed_file_hash)
                logger.info(f"Preprocessed image stored: {preprocessed_storage_key}")
            except Exception as e:
                logger.warning(f"Preprocessed image storage failed: {e}")
                preprocessed_storage_key = None

        img_metadata = self._get_image_metadata(image_input)

        # DB Init
        doc_id, pic_id = None, None
        if self.db.is_available:
            try:
                db_init = await self.db.initialize_document(
                    doc_type=doc_type,
                    storage_key=storage_key,
                    file_hash=file_hash,
                    archive_origin=archive_origin,
                    collection_type=collection_type,
                    file_size_bytes=img_metadata.get("file_size_bytes"),
                    image_width=img_metadata.get("width"),
                    image_height=img_metadata.get("height"),
                    mime_type=img_metadata.get("mime_type"),
                    force_new_picture=alternative,
                )
                if db_init:
                    doc_id, pic_id = db_init
                    logger.info(f"Document initialized: doc_id={doc_id}, pic_id={pic_id}")
                    await self.db.update_status(doc_id, "Processing", stage="HTR_Inference")
            except Exception as e:
                logger.error(f"DB init failed: {e}")
                raise HTRCoreError(f"Database initialization failed: {e}")

        # HTR Inference
        lines: List[LineResult] = []
        avg_conf = 0.0
        metrics: Dict[str, float] = {}

        try:
            async with self._inference_lock:
                lines, avg_conf, metrics = await asyncio.to_thread(
                    self.processor.process, img_processed, merge_lines=merge_lines
                )
                logger.info(f"HTR: Inference complete | Lines: {len(lines)} | Conf: {avg_conf:.3f}")
        except HTRInferenceError as e:
            logger.error(f"HTR Inference failed: {e}")
            if doc_id and self.db.is_available:
                await self.db.update_status(doc_id, "Failed", stage="HTR_Inference", error=str(e))
            raise HTRCoreError(f"Inference failed: {e}")

        # === DIAGNOSTIC: Log all detected lines ===
        if DEBUG_MODE:
            logger.info("=" * 60)
            logger.info("DETECTED LINES DEBUG")
            logger.info(f"Total lines detected: {len(lines)}")
            
            lines_with_text = [l for l in lines if l.text.strip()]
            lines_empty = [l for l in lines if not l.text.strip()]
            
            logger.info(f"Lines with text: {len(lines_with_text)}")
            logger.info(f"Lines empty: {len(lines_empty)}")
            
            # Show confidence distribution
            conf_values = [l.recognition_confidence for l in lines]
            if conf_values:
                logger.info(f"Confidence stats - min: {min(conf_values):.4f}, max: {max(conf_values):.4f}, avg: {sum(conf_values)/len(conf_values):.4f}")
            
            # Show first 10 lines
            logger.info("-" * 40)
            logger.info("First 10 lines:")
            for i, line in enumerate(lines[:10]):
                text_preview = line.text[:40] + "..." if len(line.text) > 40 else line.text
                if not text_preview:
                    text_preview = "[EMPTY]"
                logger.info(f"  Line {line.line_number}: conf={line.recognition_confidence:.4f} | bbox={line.bbox} | text='{text_preview}'")
            logger.info("=" * 60)

        # Build full text
        full_text = "\n".join([l.text for l in lines if l.text])
        
        # === DIAGNOSTIC: Log full text ===
        logger.info(f"Full text length: {len(full_text)} characters")
        if DEBUG_MODE:
            if full_text:
                preview = full_text[:200] + "..." if len(full_text) > 200 else full_text
                logger.info(f"Full text preview:\n{preview}")
            else:
                logger.warning("WARNING: Full text is EMPTY!")
                
                # Analyze empty text causes
                empty_conf = [l.recognition_confidence for l in lines if not l.text.strip()]
                if empty_conf:
                    logger.info(f"Empty lines count: {len(empty_conf)}")
                    logger.info(f"Empty lines confidence: min={min(empty_conf):.4f}, max={max(empty_conf):.4f}")
                    if all(c == 0.0 for c in empty_conf):
                        logger.warning("All empty lines have 0.0 confidence - model returned no text!")
                    elif all(c > 0.9 for c in empty_conf):
                        logger.warning("All empty lines have HIGH confidence - confidence calculation may be wrong!")

        # Language Detection
        detected_languages: Dict[str, float] = {}
        detected_language_code: Optional[str] = None

        if full_text.strip():
            try:
                detected_languages = await self._detect_language(full_text)
                if detected_languages:
                    detected_language_code = max(detected_languages, key=detected_languages.get)
                    logger.info(f"HTR: Detected languages: {detected_languages}")
            except Exception as e:
                logger.error(f"Language detection failed: {e}")
        else:
            logger.warning("Skipping language detection - no text to analyze")

        # Visualization - Use ORIGINAL image
        boxed_storage_key = None
        try:
            boxed_img = self.processor.generate_visualizations(img_original, lines)
            boxed_storage_key = self.storage.upload_boxed_image(boxed_img, file_hash)
            if pic_id and self.db.is_available:
                await self.db.update_boxed_image_path(pic_id, boxed_storage_key)
            logger.info(f"Visualization stored: {boxed_storage_key}")
        except Exception as e:
            logger.error(f"Visualization failed: {e}")

        # Persistence
        text_id = None
        if doc_id and pic_id and self.db.is_available:
            try:
                # === DIAGNOSTIC: Log persistence attempt ===
                logger.info(f"Attempting to persist {len(lines)} lines to database...")
                logger.info(f"Lines with non-empty text: {len([l for l in lines if l.text.strip()])}")
                logger.info(f"Full text to store: '{full_text[:100]}...' ({len(full_text)} chars)")
                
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
                import traceback
                logger.error(f"Traceback: {traceback.format_exc()}")
                if doc_id and self.db.is_available:
                    await self.db.update_status(doc_id, "Failed", stage="Persistence", error=str(e))

        # === FINAL DIAGNOSTIC SUMMARY ===
        if DEBUG_MODE:
            logger.info("=" * 60)
            logger.info("PROCESSING SUMMARY")
            logger.info(f"  Status: {'SUCCESS' if text_id else 'FAILED'}")
            logger.info(f"  Doc ID: {doc_id}")
            logger.info(f"  Picture ID: {pic_id}")
            logger.info(f"  Text ID: {text_id}")
            logger.info(f"  Lines found: {len(lines)}")
            logger.info(f"  Lines with text: {len([l for l in lines if l.text.strip()])}")
            logger.info(f"  Avg confidence: {avg_conf:.4f}")
            logger.info(f"  Storage key: {storage_key}")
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

    def _prepare_input(
        self,
        input_data: Union[str, Path, bytes, Image.Image]
    ) -> Tuple[Image.Image, str]:
        """Prepare image input and calculate SHA256 hash."""
        hash_func = AsyncArchXAIDatabaseHandler.calculate_sha256

        if isinstance(input_data, Image.Image):
            img = ImageOps.exif_transpose(input_data).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format='JPEG')
            if DEBUG_MODE:
                import numpy as np
                arr = np.array(img)
                logger.info(f"Input image - size: {img.size}, min: {arr.min()}, max: {arr.max()}, mean: {arr.mean():.2f}")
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