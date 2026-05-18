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
        HTR-palvelun pääluokka.
        :param language: Tunnistettava kieli (esim. 'Finnish')
        :param device: Laskentalaite ('cuda' tai 'cpu')
        :param mode: Tarkkuusasetus ('Fast', 'Balanced', 'Detailed')
        """
        self.language = language
        self.device = device
        self.mode = mode
        
        # 1. Tekoälymoottori (Core)
        self.processor = HTRStandaloneProcessor(language=language, device=device, mode=mode)
        
        # 2. Tietokantahallinta (Postgres)
        self.db = AsyncArchXAIDatabaseHandler()
        
        # 3. Objektitallennus (MinIO)
        self.storage = MinIOStorageHandler()
        
        # Lukko, jotta vain yksi kuva prosessoidaan kerrallaan GPU:lla (estää Out-of-Memory -virheet)
        self._inference_lock = asyncio.Lock()

    async def start(self):
        """Käynnistää palvelun ja muodostaa yhteydet ulkoisiin resursseihin."""
        try:
            await self.db.connect()
            self.storage.ensure_bucket()
            logger.info(f"HTR Service started. Language: {self.language}, Device: {self.processor.device}")
        except Exception as e:
            logger.error(f"Failed to start HTR Service: {e}")
            raise HTRCoreError(f"Service initialization failed: {e}")

    async def stop(self):
        """Sulkee yhteydet siististi."""
        await self.db.disconnect()
        logger.info("HTR Service stopped.")

    async def process_image(
        self, 
        image_input: Union[str, Path, bytes, Image.Image], 
        doc_type: str = "Historical_Manuscript",
        rerun: bool = False
    ) -> Dict[str, Any]:
        """
        Koko prosessointiputki: 
        Syöte -> Hash -> MinIO Upload -> DB Init -> HTR Inference -> DB Save
        """
        # A. Esikäsittely: Muutetaan syöte kuvaksi ja lasketaan hash
        img, file_hash = self._prepare_input(image_input)
        
        # B. Tarkistus: Onko kuva jo prosessoitu? (Jos rerun=False)
        if self.db.is_available and not rerun:
            existing_text = await self.db.get_transcription_by_hash(file_hash)
            if existing_text:
                logger.info(f"Image {file_hash[:10]}... already processed. Skipping.")
                return {"status": "skipped", "text": existing_text, "hash": file_hash}

        # C. RERUN: Jos pyydetty uudelleenajo, tyhjennetään vanhat tiedot
        if rerun and self.db.is_available:
            storage_key_to_delete = await self.db.clear_image_data(file_hash)
            if storage_key_to_delete:
                self.storage.delete_image(storage_key_to_delete)
                logger.info(f"Cleared previous data for hash {file_hash[:10]}...")

        # D. TALLENNUS: Ladataan kuva MinIO:on
        try:
            # upload_image hoitaa tiedostonimen (hash.jpg)
            storage_key = self.storage.upload_image(image_input, file_hash)
        except Exception as e:
            logger.error(f"MinIO upload failed: {e}")
            raise HTRCoreError(f"Failed to upload image to storage: {e}")

        # E. TIETOKANTA: Alustetaan dokumentti ja kuva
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

        # F. HTR-INFERENCE: Varsinainen tekstin tunnistus
        try:
            # Käytetään lukkoa ja asyncio.to_thread, koska processor.process on synkroninen ja raskas
            async with self._inference_lock:
                results, avg_conf, metrics = await asyncio.to_thread(self.processor.process, img)
        except HTRInferenceError as e:
            if doc_id and self.db.is_available:
                await self.db.update_status(doc_id, "Error", stage="Inference", error=str(e))
            raise

        # G. PERSISTENCE: Tallennetaan tulokset tietokantaan
        if doc_id and pic_id and self.db.is_available:
            try:
                await self.db.save_htr_results(
                    doc_id=doc_id, 
                    pic_id=pic_id, 
                    results=results, 
                    lang=self.language.lower(), 
                    model_ver="Production-v1", 
                    confidence_score=avg_conf
                )
                await self.db.update_status(doc_id, "Completed", stage="Finished")
            except HTRDatabaseError as e:
                logger.error(f"Failed to save HTR results to DB: {e}")

        # H. PALAUTUS
        return {
            "status": "success",
            "text": "\n".join([r.text for r in results]),
            "confidence": avg_conf,
            "hash": file_hash,
            "storage_key": storage_key,
            "doc_id": doc_id,
            "lines": [vars(r) for r in results],
            "metrics": metrics
        }

    def _prepare_input(self, input_data: Union[str, Path, bytes, Image.Image]) -> Tuple[Image.Image, str]:
        """
        Yhtenäistää syötteen PIL-kuvaksi ja laskee SHA256-hashin.
        """
        if isinstance(input_data, Image.Image):
            img = input_data.convert("RGB")
            # Lasketaan hash tavuista
            buf = io.BytesIO()
            img.save(buf, format='JPEG')
            img_bytes = buf.getvalue()
            h = self.db._calculate_sha256(img_bytes)
            return img, h
        
        if isinstance(input_data, bytes):
            img = Image.open(io.BytesIO(input_data)).convert("RGB")
            h = self.db._calculate_sha256(input_data)
            return img, h

        # Oletetaan että kyseessä on tiedostopolku (str tai Path)
        path = Path(input_data)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
            
        img = Image.open(path).convert("RGB")
        h = self.db._calculate_sha256(str(path))
        return img, h