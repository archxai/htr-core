import asyncio
import io
import logging
from typing import List, Optional, Union, Tuple, Dict, Any
from pathlib import Path
from PIL import Image

from .core import HTRStandaloneProcessor, LineResult, HTRInferenceError
from .database import AsyncArchXAIDatabaseHandler, HTRDatabaseError
from .exceptions import HTRCoreError

logger = logging.getLogger("htr_core.service")

class HTRService:
    def __init__(self, language: str, device: Optional[str] = None, mode: str = "Balanced"):
        self.language = language
        self.device = device
        self.mode = mode
        self.processor = HTRStandaloneProcessor(language=language, device=device, mode=mode)
        self.db = AsyncArchXAIDatabaseHandler()
        self._inference_lock = asyncio.Lock()

    async def start(self):
        await self.db.connect()
        logger.info("HTR Service started.")

    async def stop(self):
        await self.db.disconnect()
        logger.info("HTR Service stopped.")

    async def process_image(
        self, 
        image_input: Union[str, Path, bytes, Image.Image], 
        doc_type: str = "Historical_Manuscript",
        rerun: bool = False
    ) -> Dict[str, Any]:
        img, file_path_str, file_hash = self._prepare_input(image_input)
        
        if self.db.is_available and not rerun:
            existing_text = await self.db.get_transcription_by_hash(file_hash)
            if existing_text:
                return {"status": "skipped", "text": existing_text, "hash": file_hash}

        if rerun and self.db.is_available:
            await self.db.clear_image_data(file_hash)

        doc_id, pic_id = None, None
        if self.db.is_available:
            try:
                db_init = await self.db.initialize_document(doc_type=doc_type, file_path=file_path_str)
                if db_init:
                    doc_id, pic_id = db_init
                    await self.db.update_status(doc_id, "Processing", stage="Recognition")
            except HTRDatabaseError as e:
                logger.warning(f"DB Init failed: {e}")

        try:
            async with self._inference_lock:
                results, avg_conf, metrics = await asyncio.to_thread(self.processor.process, img)
        except HTRInferenceError as e:
            if doc_id and self.db.is_available:
                await self.db.update_status(doc_id, "Error", stage="Inference", error=str(e))
            raise

        if doc_id and pic_id and self.db.is_available:
            try:
                await self.db.save_htr_results(
                    doc_id=doc_id, pic_id=pic_id, results=results, 
                    lang=self.language.lower(), model_ver="Production-v1", confidence_score=avg_conf
                )
                await self.db.update_status(doc_id, "Completed", stage="Finished")
            except HTRDatabaseError as e:
                logger.error(f"Persistence failed: {e}")

        return {
            "status": "success",
            "text": "\n".join([r.text for r in results]),
            "confidence": avg_conf,
            "hash": file_hash,
            "doc_id": doc_id,
            "lines": [vars(r) for r in results],
            "metrics": metrics
        }

    def _prepare_input(self, input_data: Union[str, Path, bytes, Image.Image]) -> Tuple[Image.Image, str, str]:
        if isinstance(input_data, Image.Image):
            img = input_data.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format='JPEG')
            img_bytes = buf.getvalue()
            h = self.db._calculate_sha256(img_bytes)
            return img, "memory_buffer", h
        
        if isinstance(input_data, bytes):
            img = Image.open(io.BytesIO(input_data)).convert("RGB")
            h = self.db._calculate_sha256(input_data)
            return img, "memory_buffer", h

        path = Path(input_data)
        img = Image.open(path).convert("RGB")
        h = self.db._calculate_sha256(str(path))
        return img, str(path.absolute()), h