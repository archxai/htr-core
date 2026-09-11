"""
ArchXAI HTR API Service
=======================
FastAPI microservice for Handwritten Text Recognition.
"""
import os
import asyncio
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from htr_core.service import HTRService
from htr_core.config import LANGUAGE_MAP, LANGUAGES_FILE
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional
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

# =============================================================================
# PUBLIC URL TUNNELING (optional - for dev/demo)
# =============================================================================
PUBLIC_URL = os.getenv("PUBLIC_URL", "false").lower() == "true"

try:
    from pyngrok import ngrok as pyngrok_ngrok
    TUNNEL_AVAILABLE = True
except ImportError:
    TUNNEL_AVAILABLE = False
    logger.warning("pyngrok not installed. Run: pip install pyngrok")

# =============================================================================
# SERVICE INITIALIZATION LOCKS (prevents race condition on concurrent requests)
# =============================================================================
_global_init_lock = asyncio.Lock()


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


# =============================================================================
# SIMPLIFIED RESPONSE MODELS (for OpenAPI schema - keeps Swagger UI responsive)
# =============================================================================

class LineResultSummary(BaseModel):
    """Simplified line result for API documentation."""
    model_config = {"extra": "allow"}
    
    line_number: int
    text: str
    bbox: List[float]
    detection_confidence: float
    recognition_confidence: float
    orientation: str
    polygon: Optional[List[List[float]]] = None


class HTRProcessResponse(BaseModel):
    """Simplified response model for API documentation."""
    status: str
    text: str = Field(description="Full transcribed text")
    confidence: float = Field(description="Average recognition confidence (0-1)")
    hash: str = Field(description="SHA256 hash of the processed image")
    storage_key: Optional[str] = None
    preprocessed_storage_key: Optional[str] = None
    boxed_image_key: Optional[str] = None
    doc_id: Optional[int] = None
    text_id: Optional[int] = None
    regions_detected: int = Field(default=0, description="Number of text regions detected")
    lines: List[LineResultSummary] = Field(
        default_factory=list,
        description="Detailed line results"
    )
    metrics: Optional[Dict[str, Any]] = None
    model_version: Optional[str] = None
    language: Optional[str] = None
    inference_mode: Optional[str] = None
    preprocessing_enabled: bool = False
    preprocessing_method: Optional[str] = None
    detected_languages: Optional[Dict[str, float]] = None
    detected_language_code: Optional[str] = None
    image_metadata: Optional[Dict[str, Any]] = None


# =============================================================================
# RESPONSE SERIALIZATION
# =============================================================================

# Fields to exclude from API response (still saved to DB)
RESPONSE_EXCLUDED_FIELDS = {"region_coords", "bbox", "polygon", "segment_coords"}


def _serialize_value(value: Any) -> Any:
    """Convert a value to JSON-serializable format."""
    if value is None:
        return None
    elif isinstance(value, (str, int, float, bool)):
        return value
    elif isinstance(value, list):
        return [_serialize_value(item) for item in value]
    elif isinstance(value, tuple):
        return [_serialize_value(item) for item in value]
    elif isinstance(value, dict):
        return {k: _serialize_value(v) for k, v in value.items()}
    elif hasattr(value, 'model_dump'):
        return _serialize_value(value.model_dump())
    elif hasattr(value, 'value'):
        return str(value.value)
    else:
        try:
            return str(value)
        except:
            return None


def _serialize_htr_response(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Serialize HTR service response to JSON-compatible format.
    
    Excludes certain fields from the API response (like segment_coords)
    but these are still persisted to the database.
    """
    serialized = {}
    
    for key, value in result.items():
        if key == "lines" and isinstance(value, list):
            serialized_lines = []
            for line in value:
                if hasattr(line, 'model_dump'):
                    line_dict = line.model_dump()
                    
                    # Remove excluded fields from response
                    for excluded_field in RESPONSE_EXCLUDED_FIELDS:
                        line_dict.pop(excluded_field, None)
                    
                    # Convert non-serializable fields
                    if 'bbox' in line_dict and line_dict['bbox'] is not None:
                        line_dict['bbox'] = list(line_dict['bbox'])
                    if 'orientation' in line_dict and line_dict['orientation'] is not None:
                        orient = line_dict['orientation']
                        line_dict['orientation'] = str(orient.value) if hasattr(orient, 'value') else str(orient)
                    
                    serialized_lines.append(line_dict)
                else:
                    # Handle dict or other types
                    if isinstance(line, dict):
                        line_dict = {k: v for k, v in line.items() if k not in RESPONSE_EXCLUDED_FIELDS}
                        serialized_lines.append(_serialize_value(line_dict))
                    else:
                        serialized_lines.append(_serialize_value(line))
            serialized[key] = serialized_lines
        else:
            serialized[key] = _serialize_value(value)
    
    return serialized


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.htr_services: Dict[str, HTRService] = {}
    app.state.initialized_languages: set = set()
    app.state.languages = list(LANGUAGE_MAP.keys())
    logger.info(f"Available languages: {app.state.languages}")
    
    # ── STARTUP: Create public tunnel if enabled ──────────────────────────────
    if PUBLIC_URL and TUNNEL_AVAILABLE:
        try:
            authtoken = os.getenv("NGROK_AUTHTOKEN")
            if authtoken:
                pyngrok_ngrok.set_auth_token(authtoken)
            app.state.tunnel = pyngrok_ngrok.connect(8081)
            logger.info(f"🌍 Public URL: {app.state.tunnel.public_url}")
            print(f"\n{'='*60}")
            print(f"🚀 API running at: http://localhost:8081")
            print(f"🌍 Public URL:     {app.state.tunnel.public_url}")
            print(f"{'='*60}\n")
        except Exception as e:
            logger.error(f"Failed to create ngrok tunnel: {e}")
    
    yield
    
    # ── SHUTDOWN ──────────────────────────────────────────────────────────────
    if PUBLIC_URL and TUNNEL_AVAILABLE:
        try:
            pyngrok_ngrok.kill()
        except Exception:
            pass
    for lang, service in app.state.htr_services.items():
        await service.stop()
        logger.info(f"HTR Service for {lang} stopped.")

app = FastAPI(
    title="Development version of ArchXAI HTR API Service", 
    description="Handwritten Text Recognition API for historical manuscripts written with Finnish, "
    "Swedish, Estonian or Latvian languages.\n\n"
    "**Note:** All uploaded images are stored in local persistent storage for development and debugging. "
    "If you do not agree, don't upload anything. "
    "Project will not delete anything by request during ongoing development!",
    terms_of_service="https://centralbaltic.eu/project/archxai/",
    contact={
        "name": "Development team",
        "url": "https://www.xamk.fi/en/project/archxai/",
    },
    docs_url="/docs",
    lifespan=lifespan
)

async def get_htr_service(
    request: Request,
    lang: HTRLanguage = Query(..., description="Language of the text"),
    mode: str = Query("Balanced", enum=["Fast", "Balanced", "Accurate"], description="Inference confidence mode"),
) -> HTRService:
    """
    Get or create an HTR service for the requested language.
    """
    lang_key = lang.value.lower()
    
    if lang_key in request.app.state.htr_services:
        return request.app.state.htr_services[lang_key]
    
    async with _global_init_lock:
        if lang_key not in request.app.state.htr_services:
            try:
                service = HTRService(language=lang_key, mode=mode)
                await service.start()
                request.app.state.htr_services[lang_key] = service
                logger.info(f"Initialized HTR service for language '{lang_key}' with mode '{mode}'")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to initialize HTR service for {lang_key}: {str(e)}")

    return request.app.state.htr_services[lang_key]


@app.post("/process", response_model=HTRProcessResponse, responses={
    200: {
        "description": "Successful HTR processing",
        "content": {
            "application/json": {
                "example": {
                    "status": "success",
                    "text": "Sample transcribed text...",
                    "confidence": 0.85,
                    "hash": "abc123...",
                    "regions_detected": 5,
                    "lines": [
                        {
                            "line_number": 1,
                            "text": "First line",
                            "bbox": [10, 20, 100, 30],
                            "detection_confidence": 1.0,
                            "recognition_confidence": 0.87,
                            "orientation": "upright",
                            "polygon": [[10, 20], [100, 20], [100, 30], [10, 30]]
                        }
                    ],
                    "metrics": {
                        "total_time_sec": 2.5,
                        "detection_time_sec": 0.8,
                        "recognition_time_sec": 1.7,
                        "lines_detected": 25
                    }
                }
            }
        }
    }
})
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
        if rerun:
            file_hash = HTRService.calculate_sha256(img_bytes)
            if service.db.is_available:
                storage_key = await service.db.clear_image_data(file_hash)
                logger.info(f"Rerun: Cleared existing data for hash {file_hash[:16]}...")
                
                if storage_key:
                    object_name = storage_key.split("/")[-1]
                    deleted = service.storage.delete_image(object_name)
                    if not deleted:
                        logger.warning(f"Rerun: Could not clean up MinIO object for hash {file_hash[:16]}")

        result = await service.process_image(
            image_input=img_bytes,
            doc_type=doc_type,
            alternative=alternative,
            merge_lines=merge_lines
        )
        
        # Serialize response to ensure JSON compatibility
        # Note: segment_coords is excluded here but still saved to DB
        serialized_result = _serialize_htr_response(result)
        
        return JSONResponse(content=serialized_result)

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


@app.get("/languages")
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