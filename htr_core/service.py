"""
HTR Service - Optimized with parallel processing.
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

from .core import HTRStandaloneProcessor, LineResult, SegmentResult, HTRInferenceError
from .database import AsyncArchXAIDatabaseHandler
from .storage import MinIOStorageHandler
from .exceptions import HTRCoreError

logger = logging.getLogger("htr_core.service")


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
        
        # HTTP session for connection reuse
        self._http_client: Optional[httpx.AsyncClient] = None
        
        logger.info(f"HTR Service initialized | Language: {language} | Mode: {mode}")

    async def start(self) -> None:
        try:
            await self.db.connect()
            self.storage.ensure_bucket()
            
            # Create reusable HTTP client
            self._http_client = httpx.AsyncClient(
                timeout=10.0,
                limits=httpx.Limits(max_keepalive_connections=5, max_connections=10)
            )
            
            orphans = await self.db.purge_orphaned_documents()
            if orphans > 0:
                logger.info(f"Cleanup: Removed {orphans} orphaned documents.")
                
            logger.info(f"HTR Service started")
        except Exception as e:
            logger.error(f"Failed to start HTR Service: {e}")
            raise HTRCoreError(f"Service initialization failed: {e}")

    async def stop(self) -> None:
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
    ) -> Dict[str, Any]:
        # Update mode if provided
        if mode and mode != self.mode:
            logger.info(f"Updating inference mode: {self.mode} -> {mode}")
            self.mode = mode
            self.processor = HTRStandaloneProcessor(
                language=self.language,
                device=self.device,
                mode=self.mode
            )

        img, file_hash = self._prepare_input(image_input)
        model_meta = self.processor.get_model_metadata()
        model_version = model_meta.get("version_string", "unknown")

        logger.info(f"HTR Processing | Hash: {file_hash[:10]}... | Mode: {self.mode}")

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

        # Storage
        try:
            storage_key = self.storage.upload_image(image_input, file_hash)
        except Exception as e:
            logger.error(f"Storage upload failed: {e}")
            raise HTRCoreError(f"Failed to upload image: {e}")

        # Get image metadata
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
                    await self.db.update_status(doc_id, "Processing", stage="HTR_Inference")
            except Exception as e:
                logger.error(f"DB init failed: {e}")
                raise HTRCoreError(f"Database initialization failed: {e}")

        # Inference
        segments: List[SegmentResult] = []
        lines: List[LineResult] = []
        avg_conf = 0.0
        metrics: Dict[str, float] = {}
        
        try:
            async with self._inference_lock:
                segments, lines, avg_conf, metrics = await asyncio.to_thread(
                    self.processor.process, img
                )
                logger.info(f"HTR: Inference complete | Lines: {len(lines)} | Conf: {avg_conf:.3f}")
        except HTRInferenceError as e:
            if doc_id and self.db.is_available:
                await self.db.update_status(doc_id, "Failed", stage="HTR_Inference", error=str(e))
            raise HTRCoreError(f"Inference failed: {e}")

        # Language Detection (parallel with other tasks)
        full_text = "\n".join([r.text for r in lines])
        detected_languages: Dict[str, float] = {}
        detected_language_code: Optional[str] = None
        
        try:
            detected_languages = await self._detect_language(full_text)
            if detected_languages:
                detected_language_code = max(detected_languages, key=detected_languages.get)
                logger.info(f"HTR: Detected languages: {detected_languages}")
        except Exception as e:
            logger.error(f"Language detection failed: {e}")

        # Visualization
        boxed_storage_key = None
        try:
            boxed_img = self.processor.generate_visualizations(img, segments, lines)
            boxed_storage_key = self.storage.upload_boxed_image(boxed_img, file_hash)
            if pic_id and self.db.is_available:
                await self.db.update_boxed_image_path(pic_id, boxed_storage_key)
        except Exception as e:
            logger.error(f"Visualization failed: {e}")

        # Persistence
        text_id = None
        if doc_id and pic_id and self.db.is_available:
            try:
                text_id = await self.db.save_htr_results(
                    doc_id=doc_id,
                    pic_id=pic_id,
                    segments=segments,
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
                logger.info(f"HTR: Persistence complete for doc {doc_id}")
                
            except Exception as e:
                logger.error(f"Persistence failed: {e}")
                if doc_id and self.db.is_available:
                    await self.db.update_status(doc_id, "Failed", stage="Persistence", error=str(e))

        return {
            "status": "success",
            "text": full_text,
            "confidence": avg_conf,
            "hash": file_hash,
            "storage_key": storage_key,
            "boxed_image_key": boxed_storage_key,
            "doc_id": doc_id,
            "text_id": text_id,
            "segments": [s.model_dump() for s in segments],
            "lines": [l.model_dump() for l in lines],
            "metrics": metrics,
            "model_version": model_version,
            "language": self.language,
            "inference_mode": self.mode,
            "detected_languages": detected_languages,
            "detected_language_code": detected_language_code,
            "image_metadata": img_metadata
        }

    def _prepare_input(
        self, 
        input_data: Union[str, Path, bytes, Image.Image]
    ) -> Tuple[Image.Image, str]:
        hash_func = AsyncArchXAIDatabaseHandler.calculate_sha256

        if isinstance(input_data, Image.Image):
            img = ImageOps.exif_transpose(input_data).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format='JPEG')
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