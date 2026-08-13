import os
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Query, Request
from htr_core.service import HTRService
from htr_core.config import LANGUAGE_MAP, LANGUAGES_FILE
from contextlib import asynccontextmanager
from typing import Dict, Any
from enum import Enum

logger = logging.getLogger("api")

# 1. Dynamically generate language enum from LANGUAGE_MAP (supports JSON config)
def _build_language_enum() -> type[Enum]:
    """Create a FastAPI-compatible Enum from the loaded language map."""
    if not LANGUAGE_MAP:
        raise RuntimeError(
            f"No languages loaded from 'LANGUAGE_MAP'. "
            f"Check {LANGUAGES_FILE} and ensure Hugging Face repos are accessible."
        )
    
    # Capitalize keys for display in Swagger UI
    lang_items = {name.capitalize(): name for name in sorted(LANGUAGE_MAP.keys())}
    
    return Enum("HTRLanguage", lang_items)

# ✅ Build the enum once at module load time
HTRLanguage = _build_language_enum()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize a registry to hold services for different languages
    app.state.htr_services: Dict[str, HTRService] = {}
    app.state.languages = list(LANGUAGE_MAP.keys())
    
    logger.info(f"Available languages: {app.state.languages}")
    
    yield
    
    # Shutdown: Gracefully close connections for all initialized language services
    for lang, service in app.state.htr_services.items():
        await service.stop()
        logger.info(f"HTR Service for {lang} stopped.")

app = FastAPI(
    title="ArchXAI HTR API Service", 
    description="Handwritten Text Recognition API for historical manuscripts",
    lifespan=lifespan
)

# ✅ Dependency to provide the correct HTRService for the requested language
async def get_htr_service(
    request: Request,
    lang: HTRLanguage = Query(..., description="Language of the text")
) -> HTRService:
    """
    Dependency that returns the HTRService for the requested language.
    If the service for the language isn't loaded yet, it initializes it.
    """
    # Convert enum value to lowercase to match LANGUAGE_MAP keys
    lang_key = lang.value.lower()
    
    # Check if the service for this language is already in the cache
    if lang_key not in request.app.state.htr_services:
        try:
            # Initialize the service for this specific language
            service = HTRService(language=lang_key)
            await service.start()
            request.app.state.htr_services[lang_key] = service
            logger.info(f"Initialized HTR service for language '{lang_key}'")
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
    alternative: bool = Query(False, description="Allow storing new results for the same image using a different model version"),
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
        # Pass 'mode' to the service to update detection thresholds dynamically
        result = await service.process_image(
            image_input=img_bytes,
            doc_type=doc_type,
            rerun=rerun,
            alternative=alternative,
            mode=mode
        )
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"Internal Server Error during processing: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.get("/health")
async def health_check(request: Request):
    """
    Checks the health of the API and the status of loaded language services.
    """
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
    """
    Returns the list of available languages and their metadata.
    """
    return {
        "available_languages": list(LANGUAGE_MAP.keys()),
        "config_file": LANGUAGES_FILE,
        "total_count": len(LANGUAGE_MAP)
    }

if __name__ == "__main__":
    import uvicorn
    # Run on port 8081 to avoid conflicts with common local services
    uvicorn.run(app, host="0.0.0.0", port=8081)