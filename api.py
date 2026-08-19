"""
ArchXAI HTR API Service
=======================
FastAPI microservice for Handwritten Text Recognition.
"""
import os
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Query, Request
from htr_core.service import HTRService
from htr_core.config import LANGUAGE_MAP, LANGUAGES_FILE
from contextlib import asynccontextmanager
from typing import Dict, Any
from enum import Enum

# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================
def setup_logging():
    """Configure structured logging for the entire application."""
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    log_format = os.getenv(
        "LOG_FORMAT",
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format=log_format,
        force=True
    )
    
    for logger_name in ["htr_core", "htr_core.service", "htr_core.storage", 
                        "htr_core.database", "htr_core.core"]:
        logger_obj = logging.getLogger(logger_name)
        logger_obj.setLevel(getattr(logging, log_level, logging.INFO))
        logger_obj.propagate = True

setup_logging()
logger = logging.getLogger("api")


def _build_language_enum() -> type[Enum]:
    """Create a FastAPI-compatible Enum from the loaded language map."""
    if not LANGUAGE_MAP:
        raise RuntimeError(
            f"No languages loaded from 'LANGUAGE_MAP'. "
            f"Check {LANGUAGES_FILE} and ensure Hugging Face repos are accessible."
        )
    
    lang_items = {name.capitalize(): name for name in sorted(LANGUAGE_MAP.keys())}
    return Enum("HTRLanguage", lang_items)

HTRLanguage = _build_language_enum()

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.htr_services: Dict[str, HTRService] = {}
    app.state.languages = list(LANGUAGE_MAP.keys())
    logger.info(f"Available languages: {app.state.languages}")
    yield
    for lang, service in app.state.htr_services.items():
        await service.stop()
        logger.info(f"HTR Service for {lang} stopped.")

app = FastAPI(
    title="ArchXAI HTR API Service", 
    description="Handwritten Text Recognition API for historical manuscripts",
    lifespan=lifespan
)

async def get_htr_service(
    request: Request,
    lang: HTRLanguage = Query(..., description="Language of the text"),
    mode: str = Query("Balanced", enum=["Fast", "Balanced", "Accurate"], description="Inference confidence mode"),
) -> HTRService:
    lang_key = lang.value.lower()
    
    if lang_key not in request.app.state.htr_services:
        try:
            service = HTRService(language=lang_key, mode=mode)
            await service.start()
            request.app.state.htr_services[lang_key] = service
            logger.info(f"Initialized HTR service for language '{lang_key}' with mode '{mode}'")
        except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to initialize HTR service for {lang_key}: {str(e)}")

    return request.app.state.htr_services[lang_key]

@app.post("/process", response_model=Dict[str, Any])
async def process_image(
    file: UploadFile = File(...),
    lang: HTRLanguage = Query(..., description="Language of the text"),
    mode: str = Query("Balanced", enum=["Fast", "Balanced", "Accurate"], description="Inference confidence mode"),
    doc_type: str = Query("Historical_Manuscript", description="Document category for database"),
    rerun: bool = Query(False, description="Force re-process: delete previous DB and MinIO data"),
    alternative: bool = Query(False, description="Allow storing new results for the same image"),
    merge_lines: bool = Query(True, description="Merge overlapping line detections into complete lines"),
    service: HTRService = Depends(get_htr_service),
):
    """
    Processes an image through the full HTR pipeline:
    1. Calculates file hash and checks if already processed.
    2. Uploads the image to MinIO storage.
    3. Performs line detection and text recognition.
    4. Persists results into the PostgreSQL database.
    """
    img_bytes = await file.read()
    
    if not img_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty")

    try:
        # Handle rerun: clear existing data if requested
        if rerun:
            file_hash = HTRService.calculate_sha256(img_bytes)
            if service.db.is_available:
                await service.db.clear_image_data(file_hash)
                logger.info(f"Rerun: Cleared existing data for hash {file_hash[:16]}...")

        result = await service.process_image(
            image_input=img_bytes,
            doc_type=doc_type,
            alternative=alternative,
            merge_lines=merge_lines
        )
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"Internal Server Error during processing: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.get("/health")
async def health_check(request: Request):
    """Checks the health of the API and the status of loaded language services."""
    services_status = {
        lang: service.db.is_available 
        for lang, service in request.app.state.htr_services.items()
    }
    
    return {
        "status": "online",
        "loaded_languages": list(services_status.keys()),
        "database_connections": services_status,
        "total_services_loaded": len(services_status),
        "available_languages": request.app.state.languages,
        "config_file": LANGUAGES_FILE
    }

@app.get("/languages", response_model=Dict[str, Any])
async def list_languages():
    """Returns the list of available languages and their metadata."""
    return {
        "available_languages": list(LANGUAGE_MAP.keys()),
        "config_file": LANGUAGES_FILE,
        "total_count": len(LANGUAGE_MAP)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8081)