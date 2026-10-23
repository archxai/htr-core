"""
ArchXAI HTR API Server
======================
"""

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, ConfigDict, Field

sys.path.insert(0, str(Path(__file__).parent))

from htr_core.config import LANGUAGE_MAP, _load_languages
from htr_core.service import HTRService

# Logging setup
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("api")

LANGUAGES_FILE = Path(__file__).parent / "languages.json"


def _build_language_enum() -> type[Enum]:
    """Create a FastAPI-compatible Enum from the loaded language map."""
    if not LANGUAGE_MAP:
        _load_languages()
    
    if not LANGUAGE_MAP:
        raise RuntimeError(f"No languages loaded from '{LANGUAGES_FILE}'")
    
    lang_items = {name.capitalize(): name for name in sorted(LANGUAGE_MAP.keys())}
    return Enum("HTRLanguage", lang_items)


HTRLanguage = _build_language_enum()


class LineResultSummary(BaseModel):
    model_config = ConfigDict(frozen=True)
    line_number: int
    text: str
    confidence: float
    orientation: Optional[str] = "upright"
    bbox: Optional[List[float]] = None


class HTRProcessResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    status: str
    text: str = ""
    confidence: Optional[float] = None
    hash: str = ""
    storage_key: Optional[str] = None
    preprocessed_storage_key: Optional[str] = None
    boxed_image_key: Optional[str] = None
    doc_id: Optional[int] = None
    text_id: Optional[int] = None
    regions_detected: int = 0
    lines: List[LineResultSummary] = []
    model_version: Optional[str] = None
    language: Optional[str] = None
    inference_mode: Optional[str] = None
    preprocessing_enabled: bool = False
    preprocessing_method: Optional[str] = None
    detected_languages: Optional[Dict[str, float]] = None
    detected_language_code: Optional[str] = None
    processing_time_ms: Optional[float] = None
    image_metadata: Optional[Dict[str, Any]] = None
    cached: Optional[bool] = None


class HealthResponse(BaseModel):
    model_config = ConfigDict(frozen=True)
    status: str
    service: str = "htr-api"
    version: str = "1.0.0"
    languages: List[str]
    db_available: bool
    storage_available: bool


class LanguageInfo(BaseModel):
    model_config = ConfigDict(frozen=True)
    code: str
    name: str
    repo_id: Optional[str] = None
    description: Optional[str] = None


# Global service management
_services: Dict[str, HTRService] = {}
_services_started: Dict[str, bool] = {}


def get_htr_service(
    lang: HTRLanguage = Query(..., description="Language of the text"),
    mode: str = Query("Balanced", description="Inference confidence mode"),
) -> HTRService:
    """Get or create an HTR service instance."""
    lang_code = lang.value
    service_key = f"{lang_code}:{mode}"
    
    if service_key not in _services:
        logger.info(f"Creating new HTR service for language '{lang_code}' with mode '{mode}'")
        _services[service_key] = HTRService(language=lang_code, mode=mode)
        _services_started[service_key] = False
    
    return _services[service_key]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    logger.info("Starting HTR API server...")
    
    try:
        _load_languages()
        logger.info(f"Loaded {len(LANGUAGE_MAP)} languages: {', '.join(LANGUAGE_MAP.keys())}")
    except Exception as e:
        logger.error(f"Failed to load languages: {e}")
    
    logger.info("HTR API server started successfully")
    
    yield
    
    logger.info("Shutting down HTR API server...")
    for service_key, service in _services.items():
        try:
            if _services_started.get(service_key, False):
                await service.stop()
        except Exception as e:
            logger.error(f"Error stopping service {service_key}: {e}")
    
    _services.clear()
    _services_started.clear()
    logger.info("HTR API server shutdown complete")


app = FastAPI(
    title="ArchXAI HTR API",
    description="Handwritten Text Recognition API for historical documents",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["Root"])
async def root():
    return {"service": "ArchXAI HTR API", "version": "1.0.0", "docs": "/docs", "health": "/health", "languages": "/languages"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    db_available = False
    storage_available = False
    
    try:
        if _services:
            service = list(_services.values())[0]
            db_available = service.db.is_available
            storage_available = True
    except Exception as e:
        logger.warning(f"Health check error: {e}")
    
    return HealthResponse(
        status="healthy",
        service="htr-api",
        version="1.0.0",
        languages=list(LANGUAGE_MAP.keys()),
        db_available=db_available,
        storage_available=storage_available,
    )


@app.get("/languages", response_model=List[LanguageInfo], tags=["Languages"])
async def list_languages():
    languages = []
    for lang_code, config in LANGUAGE_MAP.items():
        if isinstance(config, dict):
            repo_id = config.get("repo")
            description = config.get("description")
        else:
            repo_id = config
            description = None
        
        languages.append(LanguageInfo(code=lang_code, name=lang_code.capitalize(), repo_id=repo_id, description=description))
    
    return languages


@app.post("/process", response_model=HTRProcessResponse, tags=["Processing"])
async def process_image(
    file: UploadFile = File(..., description="Image file to process"),
    lang: str = Query(..., description="Language of the text"),
    mode: str = Query("Balanced", description="Inference confidence mode"),
    doc_type: str = Query("Historical_Manuscript", description="Document category for database"),
    rerun: bool = Query(False, description="Force re-process"),
    alternative: bool = Query(False, description="Allow storing new results"),
    merge_lines: bool = Query(True, description="Merge overlapping line detections"),
):
    import time
    start_time = time.time()
    
    try:
        # Validate language
        lang_code = lang.lower()
        if lang_code not in LANGUAGE_MAP:
            raise HTTPException(status_code=400, detail=f"Invalid language: {lang}. Available: {list(LANGUAGE_MAP.keys())}")
        
        # Get or create service
        service_key = f"{lang_code}:{mode}"

        if service_key not in _services:
            logger.info(f"Creating new HTR service for language '{lang_code}' with mode '{mode}'")
            _services[service_key] = HTRService(language=lang_code, mode=mode)
            _services_started[service_key] = False

        service = _services[service_key]

        # Validate file type
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail=f"Invalid file type: {file.content_type}")
        
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file received")
        
        logger.info(f"Processing: file={file.filename}, size={len(image_bytes)} bytes, lang={lang_code}, mode={mode}")
        
        # IMPORTANT: Ensure service is started before processing
        if not _services_started.get(service_key, False):
            logger.info(f"Starting service {service_key}")
            await service.start()
            _services_started[service_key] = True
        
        # Process image
        result = await service.process_image(
            image_input=image_bytes,
            doc_type=doc_type,
            alternative=alternative,
            merge_lines=merge_lines,
            rerun=rerun,
            original_filename=file.filename,
        )
        
        # Build line summaries (only for non-cached results)
        lines = []
        if "lines" in result:
            for i, line_data in enumerate(result.get("lines", []), start=1):
                lines.append(LineResultSummary(
                    line_number=i,
                    text=line_data.get("text", ""),
                    confidence=line_data.get("confidence", 0.0),
                    orientation=line_data.get("orientation", "upright"),
                    bbox=line_data.get("bbox"),
                ))
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return HTRProcessResponse(
            status=result.get("status", "success"),
            text=result.get("text", ""),
            confidence=result.get("confidence"),
            hash=result.get("hash", ""),
            storage_key=result.get("storage_key"),
            preprocessed_storage_key=result.get("preprocessed_storage_key"),
            boxed_image_key=result.get("boxed_image_key"),
            doc_id=result.get("doc_id"),
            text_id=result.get("text_id"),
            regions_detected=result.get("regions_detected", 0),
            lines=lines,
            model_version=result.get("model_version"),
            language=result.get("language"),
            inference_mode=result.get("inference_mode"),
            preprocessing_enabled=result.get("preprocessing_enabled", False),
            preprocessing_method=result.get("preprocessing_method"),
            detected_languages=result.get("detected_languages"),
            detected_language_code=result.get("detected_language_code"),
            processing_time_ms=result.get("processing_time_ms", elapsed_ms),
            image_metadata=result.get("image_metadata"),
            cached=result.get("cached", False),
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Internal Server Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8081))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("api:app", host=host, port=port, log_level=LOG_LEVEL.lower())