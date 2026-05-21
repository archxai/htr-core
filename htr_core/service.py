import asyncio
import io
import logging
from typing import List, Optional, Union, Tuple, Dict, Any
from pathlib import Path
from PIL import Image

from .core import HTRStandaloneProcessor, LineResult, HTRInferenceError
from .database import AsyncArchXAIDatabaseHandler, HTRDatabaseError
from .storage import MinIOStorageHandler
from .exceptions import HTRCoreError

logger = logging.getLogger("htr_core.service")

class HTRService:
    def __init__(self, language: str, device: Optional[str] = None, mode: str = "Balanced"):
        """
        Main service class coordinating storage, database, and AI processing.
        """
        self.language = language
        self.device = device
        self.mode = mode
        
        # 1. AI Engine (Controls model loading and inference)
        self.processor = HTRStandaloneProcessor(language=language, device=device, mode=mode)
        
        # 2. Database Handler (PostgreSQL)
        self.db = AsyncArchXAIDatabaseHandler()
        
        # 3. Object Storage (MinIO)
        self.storage = MinIOStorageHandler()
        
        # Lock prevents concurrent image uploads to GPU (prevents OOM)
        self._inference_lock = asyncio.Lock()

    async def start(self):
        """Starts the service, establishes connections, and cleans up orphaned database records."""
        try:
            await self.db.connect()
            self.storage.ensure_bucket()
            
            # CLEANUP: Removes documents that lack associated images (orphans)
            orphans = await self.db.purge_orphaned_documents()
            if orphans > 0:
                logger.info(f"Cleanup: Removed {orphans} orphaned documents from database.")
                
            logger.info(f"HTR Service started. Language: {self.language}, Device: {self.processor.device}")
        except Exception as e:
            logger.error(f"Failed to start HTR Service: {e}")
            raise HTRCoreError(f"Service initialization failed: {e}")

    async def stop(self):
        """Closes connections cleanly."""
        await self.db.disconnect()
        logger.info("HTR Service stopped.")

    async def process_image(
        self, 
        image_input: Union[str, Path, bytes, Image.Image], 
        doc_type: str = "Historical_Manuscript",
        rerun: bool = False,
        alternative: bool = False
    ) -> Dict[str, Any]:
        """
        Complete processing pipeline.
        
        :param image_input: Image input as file, bytes, or PIL object.
        :param doc_type: Document type for the database.
        :param rerun: If True, deletes previous results and image from MinIO.
        :param alternative: If True, allows storing multiple model versions for the same image.
        """
        # A. Preprocessing: Converts input to PIL image and calculates SHA256 hash
        img, file_hash = self._prepare_input(image_input)
        
        # B. Dynamic Model Versioning: Fetches current model metadata from core.py
        model_meta = self.processor.get_model_metadata()
        model_version = model_meta["version_string"]

        # C. CHECK: Has this image already been processed?
        if self.db.is_available and not rerun:
            # If alternative=True, checks if THIS exact model version has processed the image
            # If alternative=False, checks if ANY model has processed the image
            search_version = model_version if alternative else None
            existing_text = await self.db.get_transcription(file_hash, search_version)
            
            if existing_text:
                logger.info(f"Image {file_hash[:10]}... already processed by "
                            f"{'this specific model' if alternative else 'some model'}. Skipping.")
                return {"status": "skipped", "text": existing_text, "hash": file_hash}

        # D. RERUN: Deletes old data from DB and MinIO
        if rerun and self.db.is_available:
            storage_key_to_delete = await self.db.clear_image_data(file_hash)
            if storage_key_to_delete:
                self.storage.delete_image(storage_key_to_delete)
                logger.info(f"Cleared previous data and storage for hash {file_hash[:10]}...")

        # E. STORAGE: Uploads image to MinIO (Content Addressable Storage)
        try:
            storage_key = self.storage.upload_image(image_input, file_hash)
        except Exception as e:
            logger.error(f"Storage upload failed: {e}")
            raise HTRCoreError(f"Failed to upload image to storage: {e}")

        # F. DATABASE: Initializes document, image, and processing status
        doc_id, pic_id = None, None
        if self.db.is_available:
            try:
                db_init = await self.db.initialize_document(
                    doc_type=doc_type, 
                    storage_key=storage_key, 
                    file_hash=file_hash
                )
                if db_init:
                    doc_id, pic_id = db_init
                    await self.db.update_status(doc_id, "Processing", stage="Recognition")
            except HTRDatabaseError as e:
                logger.warning(f"Database initialization warning: {e}")

        # G. HTR-INFERENCE: The actual text recognition process
        try:
            # Use lock and asyncio.to_thread so heavy CPU/GPU work doesn't block the event loop
            async with self._inference_lock:
                results, avg_conf, metrics = await asyncio.to_thread(self.processor.process, img)
        except HTRInferenceError as e:
            if doc_id and self.db.is_available:
                await self.db.update_status(doc_id, "Error", stage="Inference", error=str(e))
            raise

        # H. PERSISTENCE: Saves results to the database with dynamic versioning
        if doc_id and pic_id and self.db.is_available:
            try:
                await self.db.save_htr_results(
                    doc_id=doc_id, 
                    pic_id=pic_id, 
                    results=results, 
                    lang=self.language.lower(), 
                    model_ver=model_version, 
                    confidence_score=avg_conf
                )
                await self.db.update_status(doc_id, "Completed", stage="Finished")
            except HTRDatabaseError as e:
                logger.error(f"Persistence failed: {e}")

        # I. RETURN
        return {
            "status": "success",
            "text": "\n".join([r.text for r in results]),
            "confidence": avg_conf,
            "hash": file_hash,
            "storage_key": storage_key,
            "doc_id": doc_id,
            "lines": [vars(r) for r in results],
            "metrics": metrics,
            "model_version": model_version
        }

    def _prepare_input(self, input_data: Union[str, Path, bytes, Image.Image]) -> Tuple[Image.Image, str]:
        """
        Standardizes the input into a PIL image and calculates the SHA256 hash.
        """
        if isinstance(input_data, Image.Image):
            img = input_data.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format='JPEG')
            h = self.db._calculate_sha256(buf.getvalue())
            return img, h
        
        if isinstance(input_data, bytes):
            img = Image.open(io.BytesIO(input_data)).convert("RGB")
            h = self.db._calculate_sha256(input_data)
            return img, h

        path = Path(input_data)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
            
        img = Image.open(path).convert("RGB")
        h = self.db._calculate_sha256(str(path))
        return img, h