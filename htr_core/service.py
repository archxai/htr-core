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
        HTR-palvelun pääluokka, joka koordinoi tallennusta, tietokantaa ja tekoälyä.
        """
        self.language = language
        self.device = device
        self.mode = mode
        
        # 1. Tekoälymoottori (Säätelee mallien latausta ja päättelyä)
        self.processor = HTRStandaloneProcessor(language=language, device=device, mode=mode)
        
        # 2. Tietokantahallinta (PostgreSQL)
        self.db = AsyncArchXAIDatabaseHandler()
        
        # 3. Objektitallennus (MinIO)
        self.storage = MinIOStorageHandler()
        
        # Lukko estää usean kuvan samanaikaisen lähetyksen GPU:lle (estää Out-of-Memory)
        self._inference_lock = asyncio.Lock()

    async def start(self):
        """Käynnistää palvelun, muodostaa yhteydet ja siivoaa tietokannan haamut."""
        try:
            await self.db.connect()
            self.storage.ensure_bucket()
            
            # SIIVOUS: Poistetaan dokumentit, joilta puuttuvat kuvat (haamut)
            orphans = await self.db.purge_orphaned_documents()
            if orphans > 0:
                logger.info(f"Cleanup: Removed {orphans} orphaned documents from database.")
                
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
        rerun: bool = False,
        alternative: bool = False
    ) -> Dict[str, Any]:
        """
        Kokonaisvaltainen prosessointiputki.
        :param image_input: Kuva tiedostona, tavuina tai PIL-objektina.
        :param doc_type: Dokumentin tyyppi tietokantaan.
        :param rerun: Jos True, poistaa aiemmat tulokset ja kuvan MinIO:sta.
        :param alternative: Jos True, sallii usean eri malliversion tallennuksen samalle kuvalle.
        """
        # A. Esikäsittely: Muutetaan syöte kuvaksi ja lasketaan SHA256-hash
        img, file_hash = self._prepare_input(image_input)
        
        # B. Dynaaminen malliversiointi: Haetaan nykyisen mallin tiedot core.py:stä
        model_meta = self.processor.get_model_metadata()
        model_version = model_meta["version_string"]

        # C. TARKISTUS: Onko kuva jo prosessoitu?
        if self.db.is_available and not rerun:
            # Jos alternative=True, tarkistetaan onko TÄMÄ malliversio jo ajanut kuvan
            # Jos alternative=False, tarkistetaan onko KUKAAN malli ajanut kuvaa
            search_version = model_version if alternative else None
            existing_text = await self.db.get_transcription(file_hash, search_version)
            
            if existing_text:
                logger.info(f"Image {file_hash[:10]}... already processed by "
                            f"{'this specific model' if alternative else 'some model'}. Skipping.")
                return {"status": "skipped", "text": existing_text, "hash": file_hash}

        # D. RERUN: Poistetaan vanhat tiedot sekä DB:stä että MinIO:sta
        if rerun and self.db.is_available:
            storage_key_to_delete = await self.db.clear_image_data(file_hash)
            if storage_key_to_delete:
                self.storage.delete_image(storage_key_to_delete)
                logger.info(f"Cleared previous data and storage for hash {file_hash[:10]}...")

        # E. TALLENNUS: Ladataan kuva MinIO:on (Content Addressable Storage)
        try:
            storage_key = self.storage.upload_image(image_input, file_hash)
        except Exception as e:
            logger.error(f"Storage upload failed: {e}")
            raise HTRCoreError(f"Failed to upload image to storage: {e}")

        # F. TIETOKANTA: Alustetaan dokumentti, kuva ja prosessointitila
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

        # G. HTR-INFERENCE: Varsinainen tekstin tunnistus
        try:
            # Käytetään lukkoa ja asyncio.to_thread, jotta raskas CPU/GPU-työ ei blokkaa event loopia
            async with self._inference_lock:
                results, avg_conf, metrics = await asyncio.to_thread(self.processor.process, img)
        except HTRInferenceError as e:
            if doc_id and self.db.is_available:
                await self.db.update_status(doc_id, "Error", stage="Inference", error=str(e))
            raise

        # H. PERSISTENCE: Tallennetaan tulokset tietokantaan dynaamisella versiolla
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

        # I. PALAUTUS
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
        Yhtenäistää syötteen PIL-kuvaksi ja laskee SHA256-hashin.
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