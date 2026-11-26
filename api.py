# api.py
"""
ArchXAI HTR API Server
======================
"""

import asyncio
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Literal, Union

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict

sys.path.insert(0, str(Path(__file__).parent))

from htr_core.config import (CYRILLIC_OPTIONAL, INFERENCE_MODES, LANGUAGE_MAP, SHARED_MODELS,
                             _load_languages, cyrillic_support, detector_for, primary_model)
from htr_core.service import HTRService

# =============================================================================
# LOAD LANGUAGES AT IMPORT TIME (before FastAPI starts)
# =============================================================================
_load_languages()

# Build Literal type from loaded languages for Swagger dropdown
AVAILABLE_LANGUAGES = sorted(LANGUAGE_MAP.keys())
if AVAILABLE_LANGUAGES:
    _LangLiteralType = Literal[tuple(AVAILABLE_LANGUAGES)]
else:
    _LangLiteralType = str
    AVAILABLE_LANGUAGES = ["finnish", "swedish", "estonian", "latvian"]

# Logging setup
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("api")

# Maximum file size: 50 MB
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024

# Ngrok configuration
PUBLIC_URL = os.getenv("PUBLIC_URL", "false").lower() in ("true", "1", "yes")
NGROK_AUTHTOKEN = os.getenv("NGROK_AUTHTOKEN")

# Try to import pyngrok - it's optional
try:
    import pyngrok.ngrok as pyngrok_ngrok
    TUNNEL_AVAILABLE = True
except ImportError:
    TUNNEL_AVAILABLE = False
    logger.warning("pyngrok not installed. Ngrok tunnel will not be available. Install with: pip install pyngrok")


class LineResultSummary(BaseModel):
    """Summary of a recognized text line for API responses."""
    model_config = ConfigDict(frozen=True)
    line_number: int
    text: str
    confidence: Optional[float] = None              # text recognition confidence
    detection_confidence: Optional[float] = None    # line detection confidence
    orientation: Optional[str] = None               # not reported by nafrec
    bbox: Optional[Tuple[int, int, int, int]] = None
    segment_id: Optional[str] = None                # region number (reading order)
    script: Optional[str] = None                    # latin / cyrillic (script classification)
    script_confidence: Optional[float] = None


class HTRProcessResponse(BaseModel):
    """Full response model for /process endpoint."""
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
    model_details: Optional[Dict[str, Any]] = None
    language: Optional[str] = None
    inference_mode: Optional[str] = None
    cyrillic_detection: bool = False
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
    engines_running: List[str] = []
    public_url: Optional[str] = None


class LanguageInfo(BaseModel):
    model_config = ConfigDict(frozen=True)
    code: str                           # value for /process?lang=
    name: str                           # display name
    language: str                       # stored in Texts.user_chosen_language
    repo_id: Optional[str] = None       # main recognition model
    description: Optional[str] = None
    short_description: Optional[str] = None
    recognizer: str = "trocr"           # trocr | ppocr
    detector: str = "rfdetr"            # rfdetr | paddle
    cyrillic: str = "none"              # none | optional (cyrillic=true allowed) | always
    cyrillic_model: Optional[str] = None
    models: Dict[str, str] = {}


# Global service management: one HTRService for all languages and modes;
# nafrec engines (per language + mode) are started on demand inside it.
_service: Optional[HTRService] = None
_service_started = False
_service_lock = asyncio.Lock()
_public_url: Optional[str] = None


async def get_started_service() -> HTRService:
    """Create and start the HTR service on first use."""
    global _service, _service_started
    async with _service_lock:
        if _service is None:
            _service = HTRService()
        if not _service_started:
            await _service.start()
            _service_started = True
    return _service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle."""
    global _public_url
    
    logger.info("Starting HTR API server...")
    logger.info(f"Loaded {len(AVAILABLE_LANGUAGES)} languages: {', '.join(AVAILABLE_LANGUAGES)}")
    
    # ── STARTUP: Create public tunnel if enabled ──────────────────────────────
    if PUBLIC_URL and TUNNEL_AVAILABLE:
        try:
            if NGROK_AUTHTOKEN:
                pyngrok_ngrok.set_auth_token(NGROK_AUTHTOKEN)
            
            port = int(os.getenv("PORT", 8081))
            tunnel = pyngrok_ngrok.connect(port)
            _public_url = tunnel.public_url
            
            logger.info(f"🌍 Ngrok tunnel created: {_public_url}")
            print(f"\n{'='*60}")
            print(f"🚀 API running at: http://localhost:{port}")
            print(f"🌍 Public URL:     {_public_url}")
            print(f"{'='*60}\n")
        except Exception as e:
            logger.warning(f"Failed to create ngrok tunnel: {e}. Starting without public URL.")
            _public_url = None
    elif PUBLIC_URL and not TUNNEL_AVAILABLE:
        logger.warning("PUBLIC_URL=true but pyngrok is not installed. Install with: pip install pyngrok")
    
    logger.info("HTR API server started successfully")
    
    yield
    
    # ── SHUTDOWN ──────────────────────────────────────────────────────────────
    if PUBLIC_URL and TUNNEL_AVAILABLE and _public_url:
        try:
            pyngrok_ngrok.kill()
            logger.info("Ngrok tunnel closed")
        except Exception:
            pass
    
    logger.info("Shutting down HTR API server...")
    global _service, _service_started
    if _service is not None:
        try:
            if _service_started:
                await _service.stop()
            else:
                await _service.registry.close_all()
        except Exception as e:
            logger.error(f"Error stopping HTR service: {e}")
    _service = None
    _service_started = False
    _public_url = None
    logger.info("HTR API server shutdown complete")


app = FastAPI(
    title="ArchXAI HTR API",
    description="Handwritten Text Recognition API for historical documents",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["Root"])
async def root():
    return {
        "service": "ArchXAI HTR API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "languages": "/languages",
        "public_url": _public_url
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    db_available = False
    storage_available = False
    engines: List[str] = []

    try:
        if _service is not None:
            db_available = _service.db.is_available
            storage_available = _service_started
            engines = _service.registry.running
    except Exception as e:
        logger.warning(f"Health check error: {e}")
    
    return HealthResponse(
        status="healthy",
        service="htr-api",
        version="1.0.0",
        languages=AVAILABLE_LANGUAGES,
        db_available=db_available,
        storage_available=storage_available,
        public_url=_public_url,
        engines_running=engines,
    )


@app.get("/languages", response_model=List[LanguageInfo], tags=["Languages"])
async def list_languages():
    """List all available languages with their configurations."""
    languages = []
    model_fields = ("recognition_model", "cyrillic_recognition_model", "ppocr_model")
    for lang_code, config in LANGUAGE_MAP.items():
        languages.append(LanguageInfo(
            code=lang_code,
            name=config.get("name") or lang_code.capitalize(),
            language=config.get("db_language") or lang_code,
            repo_id=primary_model(config),
            description=config.get("description"),
            short_description=config.get("short_description"),
            recognizer=config.get("recognizer", "trocr"),
            detector=detector_for(config),
            cyrillic=cyrillic_support(config),
            cyrillic_model=(config.get("cyrillic_recognition_model")
                            or (SHARED_MODELS.get("cyrillic_recognition_model")
                                if cyrillic_support(config) == CYRILLIC_OPTIONAL else None)),
            models={k: config[k] for k in model_fields if config.get(k)},
        ))
    
    return languages


@app.post("/process", response_model=HTRProcessResponse, tags=["Processing"])
async def process_image(
    file: UploadFile = File(..., description="Image file to process"),
    lang: _LangLiteralType = Query(..., description="Language of the text"),
    mode: Literal["Fast", "Balanced", "Accurate"] = Query("Balanced", description="Inference confidence mode"),
    doc_type: str = Query("Historical_Manuscript", description="Document category for database"),
    rerun: bool = Query(False, description="Force re-process"),
    alternative: bool = Query(False, description="Allow storing new results"),
    merge_lines: bool = Query(True, description="Deprecated, ignored: nafrec always merges overlapping line detections"),
    cyrillic: bool = Query(False, description="Also detect Cyrillic lines: script classification routes "
                           "them to the Cyrillic model. For languages whose 'cyrillic' is 'optional' in /languages"),
):
    start_time = time.time()
    
    try:
        # Validate language
        lang_code = lang.lower()
        if lang_code not in LANGUAGE_MAP:
            raise HTTPException(status_code=400, detail=f"Invalid language: {lang}. Available: {list(LANGUAGE_MAP.keys())}")
        support = cyrillic_support(LANGUAGE_MAP[lang_code])
        if cyrillic and support != CYRILLIC_OPTIONAL:
            raise HTTPException(
                status_code=400,
                detail=(f"cyrillic=true is not available for '{lang_code}': "
                        + ("it always detects Cyrillic" if support == "always"
                           else "it has no latin model to combine with")))
        
        # Validate file type
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail=f"Invalid file type: {file.content_type}")
        
        # Read with size check
        image_bytes = await file.read()
        
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file received")
        
        # Add file size bound check
        if len(image_bytes) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large: {len(image_bytes):,} bytes. Maximum allowed: {MAX_FILE_SIZE_BYTES:,} bytes (50 MB)"
            )
        
        logger.info(f"Processing: file={file.filename}, size={len(image_bytes):,} bytes, lang={lang}, mode={mode}")
        
        service = await get_started_service()

        # Process image
        result = await service.process_image(
            image_input=image_bytes,
            language=lang_code,
            mode=mode,
            cyrillic=cyrillic,
            doc_type=doc_type,
            alternative=alternative,
            merge_lines=merge_lines,
            rerun=rerun,
            original_filename=file.filename,
        )
        
        # Build line summaries
        lines = []
        if "lines" in result:
            for line_data in result.get("lines", []):
                lines.append(LineResultSummary(
                    line_number=line_data.get("line_number", len(lines) + 1),
                    text=line_data.get("text", ""),
                    confidence=line_data.get("confidence"),
                    detection_confidence=line_data.get("detection_confidence"),
                    orientation=line_data.get("orientation"),
                    bbox=line_data.get("bbox"),
                    segment_id=line_data.get("segment_id"),
                    script=line_data.get("script"),
                    script_confidence=line_data.get("script_confidence"),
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
            model_details=result.get("model_details"),
            language=result.get("language"),
            inference_mode=result.get("inference_mode"),
            cyrillic_detection=bool(result.get("cyrillic_detection")),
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