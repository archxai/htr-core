import asyncio
import io
import logging
from typing import List, Optional, Union, Tuple, Dict, Any
from pathlib import Path
from PIL import Image

from .core import HTRStandaloneProcessor, LineResult, SegmentResult, HTRInferenceError
from .database import AsyncArchXAIDatabaseHandler, HTRDatabaseError
from .storage import MinIOStorageHandler
from .exceptions import HTRCoreError

logger = logging.getLogger("htr_core.service")

class HTRService:
    def __init__(self, language: str, device: Optional[str] = None, mode: str = "Balanced"):
        self.language = language
        self.device = device
        self.mode = mode
        self.processor = HTRStandaloneProcessor(language=language, device=device, mode=mode)
        self.db = AsyncArchXAIDatabaseHandler()
        self.storage = MinIOStorageHandler()
        self._inference_lock = asyncio.Lock()

    async def start(self):
        try:
            await self.db.connect()
            self.storage.ensure_bucket()
            orphans = await self.db.purge_orphaned_documents()
            if orphans > 0:
                logger.info(f"Cleanup: Removed {orphans} orphaned documents.")
            logger.info(f"HTR Service started. Language: {self.language}, Device: {self.processor.device}")
        except Exception as e:
            logger.error(f"Failed to start HTR Service: {e}")
            raise HTRCoreError(f"Service initialization failed: {e}")

    async def stop(self):
        await self.db.disconnect()
        logger.info("HTR Service stopped.")

    async def process_image(
        self, 
        image_input: Union[str, Path, bytes, Image.Image], 
        doc_type: str = "Historical_Manuscript",
        rerun: bool = False,
        alternative: bool = False
    ) -> Dict[str, Any]:
        img, file_hash = self._prepare_input(image_input)
        model_meta = self.processor.get_model_metadata()
        model_version = model_meta["version_string"]

        if self.db.is_available and not rerun:
            search_version = model_version if alternative else None
            existing_text = await self.db.get_transcription(file_hash, search_version)
            if existing_text:
                logger.info(f"Image {file_hash[:10]} already processed. Skipping.")
                return {"status": "skipped", "text": existing_text, "hash": file_hash}

        if rerun and self.db.is_available:
            storage_key_to_delete = await self.db.clear_image_data(file_hash)
            if storage_key_to_delete:
                self.storage.delete_image(storage_key_to_delete)

        try:
            storage_key = self.storage.upload_image(image_input, file_hash)
        except Exception as e:
            logger.error(f"Storage upload failed: {e}")
            raise HTRCoreError(f"Failed to upload image: {e}")

        doc_id, pic_id = None, None
        if self.db.is_available:
            try:
                db_init = await self.db.initialize_document(doc_type, storage_key, file_hash)
                if db_init:
                    doc_id, pic_id = db_init
                    await self.db.update_status(doc_id, "Processing", stage="Recognition")
            except HTRDatabaseError as e:
                logger.warning(f"DB init warning: {e}")

        try:
            async with self._inference_lock:
                segments, lines, avg_conf, metrics = await asyncio.to_thread(self.processor.process, img)
        except HTRInferenceError as e:
            if doc_id and self.db.is_available:
                await self.db.update_status(doc_id, "Error", stage="Inference", error=str(e))
            raise

        if doc_id and pic_id and self.db.is_available:
            try:
                await self.db.save_htr_results(doc_id, pic_id, segments, lines, self.language.lower(), model_version, avg_conf)
                await self.db.update_status(doc_id, "Completed", stage="Finished")
            except HTRDatabaseError as e:
                logger.error(f"Persistence failed: {e}")

        return {
            "status": "success",
            "text": "\n".join([r.text for r in lines]),
            "confidence": avg_conf,
            "hash": file_hash,
            "storage_key": storage_key,
            "doc_id": doc_id,
            "segments": [vars(s) for s in segments],
            "lines": [vars(l) for l in lines],
            "metrics": metrics,
            "model_version": model_version
        }

    def _prepare_input(self, input_data: Union[str, Path, bytes, Image.Image]) -> Tuple[Image.Image, str]:
        # Use the static method to ensure hashing doesn't depend on pool state
        hash_func = AsyncArchXAIDatabaseHandler.calculate_sha256

        if isinstance(input_data, Image.Image):
            img = input_data.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format='JPEG')
            return img, hash_func(buf.getvalue())
        
        if isinstance(input_data, bytes):
            img = Image.open(io.BytesIO(input_data)).convert("RGB")
            return img, hash_func(input_data)

        path = Path(input_data)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        img = Image.open(path).convert("RGB")
        return img, hash_func(str(path))