# htr_core/service.py
"""
HTR Service - Pipeline Orchestrator
====================================
"""

import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import httpx
from PIL import Image

from .core import HTRStandaloneProcessor
from .database import AsyncArchXAIDatabaseHandler
from .exceptions import HTRCoreError
from .storage import MinIOStorageHandler

logger = logging.getLogger(__name__)

# MIME type mapping
MIME_TYPES = {
    'JPEG': 'image/jpeg', 'JPG': 'image/jpeg', 'PNG': 'image/png',
    'GIF': 'image/gif', 'TIFF': 'image/tiff', 'BMP': 'image/bmp',
    'WEBP': 'image/webp',
}

# Bit depth mapping
MODE_BIT_DEPTH = {
    '1': 1, 'L': 8, 'LA': 16, 'P': 8, 'PA': 16,
    'RGB': 24, 'RGBX': 32, 'RGBA': 32, 'CMYK': 32,
    'YCbCr': 24, 'LAB': 24, 'HSV': 24,
}

# EXIF resolution unit mapping (standard EXIF tag 296)
EXIF_RESOLUTION_UNIT_MAP = {
    1: 'none',
    2: 'inch',
    3: 'cm',
    4: 'mm',
    5: 'um',
}

# Maximum allowed length for string values
MAX_STRING_LENGTH = 10000


def _parse_exif_datetime(exif_string: Optional[str]) -> Optional[datetime]:
    """Parse EXIF datetime string to datetime object."""
    if not exif_string:
        return None
    try:
        parsed = datetime.strptime(exif_string, "%Y:%m:%d %H:%M:%S")
        return parsed.replace(tzinfo=timezone.utc)
    except ValueError:
        logger.debug(f"Failed to parse EXIF datetime: {exif_string}")
        return None


def _parse_exif_resolution_unit(value: Optional[int]) -> Optional[str]:
    """Parse EXIF resolution unit to human-readable string."""
    if value is None:
        return None
    return EXIF_RESOLUTION_UNIT_MAP.get(value)


def datetime_to_str(value: datetime) -> str:
    """
    Convert datetime to ISO 8601 string for JSON serialization.
    
    Use this when you need to serialize datetime for JSON (e.g., API responses).
    For database storage via asyncpg, keep datetime objects as-is.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        # Ensure timezone-aware
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)


def sanitize_for_json(
    value: Any, 
    max_length: int = MAX_STRING_LENGTH,
    preserve_datetime: bool = True
) -> Any:
    """
    Recursively sanitize any value for safe JSON serialization.
    
    Handles:
    - Null bytes (0x00) which break PostgreSQL UTF-8
    - Control characters that break JSON
    - Binary data from EXIF
    - Non-serializable objects
    
    IMPORTANT: By default, datetime objects are PRESERVED for asyncpg compatibility.
    Use datetime_to_str() separately if you need ISO strings in JSON output.
    
    Args:
        value: Any value to sanitize
        max_length: Maximum string length to prevent oversized data
        preserve_datetime: If True, keep datetime objects as-is (for asyncpg).
                          If False, convert to ISO string (for JSON API responses).
        
    Returns:
        JSON-safe sanitized value
    """
    if value is None:
        return None
    
    # Handle datetime objects - PRESERVE for asyncpg compatibility
    if isinstance(value, datetime):
        if preserve_datetime:
            # Keep as datetime object for asyncpg to encode properly
            if value.tzinfo is None:
                return value.replace(tzinfo=timezone.utc)
            return value
        else:
            # Convert to ISO string for JSON serialization
            return datetime_to_str(value)
    
    # Handle date objects (no time component)
    if hasattr(value, 'date') and not isinstance(value, datetime):
        # It's a date but not datetime - convert to string
        return str(value)[:max_length] if value else None
    
    # Handle bytes - decode safely
    if isinstance(value, bytes):
        try:
            # Remove null bytes and decode
            cleaned = value.replace(b'\x00', b'')
            return cleaned.decode('utf-8', errors='replace')[:max_length]
        except Exception:
            return None
    
    # Handle strings
    if isinstance(value, str):
        # Remove null bytes (invalid in UTF-8)
        cleaned = value.replace('\x00', '')
        # Remove other control characters except those allowed in JSON (\n, \r, \t)
        cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', cleaned)
        return cleaned.strip()[:max_length] if cleaned else None
    
    # Handle numbers
    if isinstance(value, (int, float)):
        # Handle NaN and Infinity which are invalid in JSON
        if isinstance(value, float):
            if value != value:  # NaN check
                return None
            if value == float('inf') or value == float('-inf'):
                return None
        return value
    
    # Handle booleans
    if isinstance(value, bool):
        return value
    
    # Handle lists/tuples
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            sanitized = sanitize_for_json(item, max_length, preserve_datetime)
            if sanitized is not None:
                result.append(sanitized)
        return result if result else None
    
    # Handle dictionaries
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            # Sanitize key - must be string
            clean_key = sanitize_for_json(k, max_length, preserve_datetime)
            if clean_key is not None and isinstance(clean_key, str):
                sanitized = sanitize_for_json(v, max_length, preserve_datetime)
                if sanitized is not None:
                    result[clean_key] = sanitized
        return result if result else None
    
    # Handle other types - convert to string safely
    try:
        result = str(value)
        return sanitize_for_json(result, max_length, preserve_datetime)
    except Exception:
        return None


def safe_json_dumps(data: Any, max_length: int = MAX_STRING_LENGTH) -> Optional[str]:
    """
    Safely serialize data to JSON string for API responses.
    
    Use this for JSON serialization where datetime objects should be
    converted to ISO strings (e.g., for HTTP API responses).
    
    For database storage via asyncpg, pass data directly to sanitize_for_json()
    with preserve_datetime=True (the default).
    
    Args:
        data: Data to serialize
        max_length: Maximum length for string values
        
    Returns:
        Valid JSON string or None if serialization fails
    """
    if data is None:
        return None
    
    try:
        # Sanitize with datetime converted to ISO strings for JSON
        sanitized = sanitize_for_json(data, max_length, preserve_datetime=False)
        
        if sanitized is None:
            return None
        
        # Serialize to JSON with ensure_ascii=False for unicode
        return json.dumps(sanitized, ensure_ascii=False, separators=(',', ':'))
    except Exception as e:
        logger.warning(f"JSON serialization failed: {e}")
        return None


def _sanitize_string(value: Any) -> Optional[str]:
    """
    Legacy function - kept for backward compatibility.
    
    Remove null bytes and other invalid UTF-8 characters from a value,
    returning a safe string or None.
    """
    if value is None:
        return None
    
    sanitized = sanitize_for_json(value, preserve_datetime=False)
    
    if isinstance(sanitized, str):
        return sanitized
    
    if sanitized is not None:
        return str(sanitized)[:MAX_STRING_LENGTH]
    
    return None


def extract_metadata_from_image(
    img: Image.Image,
    image_bytes: bytes,
    original_filename: Optional[str] = None
) -> Dict[str, Any]:
    """Extract comprehensive metadata from a PIL Image."""
    width, height = img.size
    format_str = img.format or "UNKNOWN"
    mime_type = MIME_TYPES.get(format_str.upper(), "application/octet-stream")
    
    extension = None
    if original_filename:
        ext = Path(original_filename).suffix.lower()
        extension = ext.lstrip(".") if ext else None
    
    color_mode = img.mode
    bit_depth = MODE_BIT_DEPTH.get(img.mode)
    has_alpha = color_mode in ("RGBA", "LA", "PA") and color_mode.endswith("A")
    
    compression_type = format_str
    compression_quality = None
    
    # EXIF extraction with proper sanitization
    raw_exif_data = None
    exif_make = exif_model = exif_datetime_str = exif_software = None
    exif_datetime: Optional[datetime] = None
    exif_orientation = exif_x_resolution = exif_y_resolution = None
    exif_resolution_unit: Optional[str] = None
    
    try:
        exif = img.getexif()
        if exif:
            # Build EXIF dictionary with sanitized values
            sanitized_exif = {}
            for k, v in exif.items():
                clean_value = sanitize_for_json(v, preserve_datetime=False)
                if clean_value is not None:
                    # Limit key length too
                    clean_key = str(k)[:100]
                    sanitized_exif[clean_key] = clean_value
            
            # Serialize to JSON string for storage
            if sanitized_exif:
                raw_exif_data = safe_json_dumps(sanitized_exif)
            
            # Extract individual EXIF fields with sanitization
            exif_make = sanitize_for_json(exif.get(271), preserve_datetime=False)
            exif_model = sanitize_for_json(exif.get(272), preserve_datetime=False)
            exif_datetime_str = sanitize_for_json(exif.get(306), preserve_datetime=False)
            exif_software = sanitize_for_json(exif.get(305), preserve_datetime=False)
            exif_datetime = _parse_exif_datetime(exif_datetime_str)
            exif_orientation = exif.get(274)
            
            x_res = exif.get(282)
            if x_res is not None:
                try:
                    exif_x_resolution = float(x_res)
                except (ValueError, TypeError):
                    pass
            
            y_res = exif.get(283)
            if y_res is not None:
                try:
                    exif_y_resolution = float(y_res)
                except (ValueError, TypeError):
                    pass
            
            exif_resolution_unit_raw = exif.get(296)
            exif_resolution_unit = _parse_exif_resolution_unit(exif_resolution_unit_raw)
    except Exception as e:
        logger.debug(f"EXIF extraction failed: {e}")
    
    return {
        "file_size_bytes": len(image_bytes),
        "image_width": width,
        "image_height": height,
        "mime_type": mime_type,
        "original_filename": _sanitize_string(original_filename),
        "original_extension": _sanitize_string(extension),
        "exif_make": exif_make,
        "exif_model": exif_model,
        "exif_datetime": exif_datetime_str,
        "exif_software": exif_software,
        "exif_orientation": exif_orientation,
        "exif_x_resolution": exif_x_resolution,
        "exif_y_resolution": exif_y_resolution,
        "exif_resolution_unit": exif_resolution_unit,
        "color_mode": color_mode,
        "bit_depth": bit_depth,
        "has_alpha": has_alpha,
        "compression_type": compression_type,
        "compression_quality": compression_quality,
        "raw_exif_data": raw_exif_data,  # Already a JSON string
    }


class HTRService:
    """High-level HTR service orchestrator."""
    
    def __init__(self, language: str, device: Optional[str] = None, mode: str = "Balanced"):
        self.language = language.lower()
        self.mode = mode
        self.processor = HTRStandaloneProcessor(language, device, mode)
        self.db = AsyncArchXAIDatabaseHandler()
        self.storage = MinIOStorageHandler()
        self.lock = asyncio.Lock()
        self.http: Optional[httpx.AsyncClient] = None
        
        self.langdetect_url = os.getenv('LANGDETECT_ENDPOINT', 'http://langdetect-archxai/detectlanguage')
        self.preprocess_url = os.getenv('PREPROCESS_URL', 'http://image-enhance-archxai/preprocess')
        self.preprocessing_method = os.getenv('PREPROCESSING_METHOD', 'auto')
        
        logger.info(f"HTRService initialized for language '{language}', mode '{mode}'")

    async def start(self) -> None:
        """Initialize connections and resources."""
        await self.db.connect()
        self.storage.ensure_bucket()
        self.http = httpx.AsyncClient(timeout=60.0)
        logger.info("HTR service started")

    async def stop(self) -> None:
        """Cleanup resources."""
        if self.http:
            await self.http.aclose()
            self.http = None
        await self.db.disconnect()
        await self.processor.close()
        logger.info("HTR service stopped")

    @staticmethod
    def calculate_sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    async def _preprocess(self, img: Image.Image) -> Tuple[Image.Image, str]:
        """Preprocess image using external image-enhance service."""
        if not self.http:
            return img, "none"
            
        try:
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=95)
            image_bytes = buffer.getvalue()
            image_b64 = base64.b64encode(image_bytes).decode()
            
            response = await self.http.post(
                self.preprocess_url,
                json={"image_base64": image_b64, "method": self.preprocessing_method},
                timeout=30.0
            )
            response.raise_for_status()
            
            result = response.json()
            method_used = result.get("method_used", "auto")
            preprocessed_b64 = result.get("preprocessed_base64", image_b64)
            preprocessed_bytes = base64.b64decode(preprocessed_b64)
            preprocessed_img = Image.open(io.BytesIO(preprocessed_bytes))
            
            logger.info(f"Preprocessed image using method: {method_used}")
            return preprocessed_img, method_used
            
        except Exception as e:
            logger.warning(f"Preprocessing failed: {e}, using original image")
            return img, "none"

    async def _detect(self, text: str) -> Dict[str, float]:
        """
        Detect language of transcribed text via langdetect service.
        
        Returns:
            Dict of {lang_code: confidence} sorted by confidence descending.
            Example: {"fi": 0.88, "en": 0.08, "sv": 0.03}
        """
        if not self.http or not text or not text.strip():
            logger.debug("Skipping language detection: empty text or no HTTP client")
            return {}
        
        try:
            logger.info(f"Calling langdetect service at {self.langdetect_url}")
            
            response = await self.http.post(
                self.langdetect_url,
                json={"text": text[:10000]},  # Limit text length
                timeout=30.0
            )
            response.raise_for_status()
            result = response.json()
            
            # Validate response format
            if not isinstance(result, dict):
                logger.warning(f"Language detection returned non-dict: {type(result)}")
                return {}
            
            # Filter to only valid language codes with numeric confidence
            detections = {}
            for lang_code, confidence in result.items():
                if not isinstance(lang_code, str) or not lang_code.isalpha() or len(lang_code) > 10:
                    continue
                if not isinstance(confidence, (int, float)):
                    continue
                conf = float(confidence)
                if 0 <= conf <= 1:
                    detections[lang_code] = conf
            
            # Sort by confidence (descending) - highest confidence first
            detections = dict(sorted(detections.items(), key=lambda x: x[1], reverse=True))
            
            if not detections:
                logger.warning("No valid language detections found in response")
                return {}
            
            logger.info(f"Detected languages: {detections}")
            return detections
            
        except httpx.TimeoutException:
            logger.warning(f"Language detection timed out after 30s")
            return {}
        except httpx.HTTPStatusError as e:
            logger.warning(f"Language detection HTTP error: {e.response.status_code}")
            return {}
        except Exception as e:
            logger.warning(f"Language detection failed: {e}")
            return {}

    async def process_image(
        self,
        image_input: Union[str, Path, bytes, Image.Image],
        doc_type: str = "Historical_Manuscript",
        alternative: bool = False,
        merge_lines: bool = True,
        rerun: bool = False,
        original_filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Process a single image through the HTR pipeline."""
        import time
        start_time = time.time()
        
        try:
            # Load image
            if isinstance(image_input, (str, Path)):
                path = Path(image_input)
                if original_filename is None:
                    original_filename = path.name
                img = Image.open(path).convert("RGB")
            elif isinstance(image_input, bytes):
                img = Image.open(io.BytesIO(image_input)).convert("RGB")
            elif isinstance(image_input, Image.Image):
                img = image_input.convert("RGB")
            else:
                raise ValueError(f"Unsupported image input type: {type(image_input)}")
            
            # Calculate hash
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=95)
            image_bytes = buffer.getvalue()
            file_hash = self.calculate_sha256(image_bytes)
            
            # Check cache
            if not rerun and not alternative:
                existing_text = await self.db.get_transcription(file_hash)
                if existing_text:
                    logger.info(f"Cache hit for {file_hash}")
                    return {
                        "status": "cached",
                        "text": existing_text,
                        "hash": file_hash,
                        "confidence": None,
                        "cached": True
                    }
            
            # Clear existing data if rerun
            if rerun:
                await self.db.clear_image_data(file_hash)
            
            # Extract FULL metadata BEFORE preprocessing
            metadata = extract_metadata_from_image(img, image_bytes, original_filename)
            
            # Preprocess image
            preprocessed_img, preprocess_method = await self._preprocess(img)
            
            # Add preprocessing info to metadata
            metadata["preprocessing_method"] = preprocess_method
            preprocessed_storage_key = None
            
            if preprocess_method != "none":
                # NOTE: datetime objects are kept as-is for asyncpg compatibility
                # Do NOT convert to string before storing to database
                metadata["preprocessed_at"] = datetime.now(timezone.utc)
                metadata["preprocessing_version"] = "1.0"
                preprocessed_buffer = io.BytesIO()
                preprocessed_img.save(preprocessed_buffer, format='JPEG', quality=95)
                preprocessed_bytes = preprocessed_buffer.getvalue()
                preprocessed_storage_key = self.storage.upload_image(preprocessed_bytes, f"{file_hash}_preprocessed")
                metadata["preprocessed_image_path"] = preprocessed_storage_key
            else:
                metadata["preprocessed_image_path"] = None
            
            # Upload original to MinIO (AFTER metadata extraction, BEFORE DB)
            storage_key = self.storage.upload_image(image_bytes, file_hash)
            
            # Sanitize metadata for database - PRESERVE datetime objects
            # asyncpg will handle datetime encoding to PostgreSQL TIMESTAMPTZ
            sanitized_metadata = sanitize_for_json(metadata, preserve_datetime=True)
            
            # Initialize document with sanitized metadata
            doc_id, pic_id = await self.db.initialize_document(
                doc_type=doc_type,
                storage_key=storage_key,
                file_hash=file_hash,
                archive_origin='htr-core',
                collection_type=doc_type,
                metadata=sanitized_metadata,
                force_new_picture=alternative
            )
            
            # Run HTR inference
            async with self.lock:
                lines, confidence, metrics = await self.processor.process_async(
                    preprocessed_img if preprocess_method != "none" else img,
                    merge_lines=merge_lines
                )
            
            # Get model metadata
            model_metadata = self.processor.get_model_metadata()
            logger.info(f"Model metadata keys: {model_metadata.keys() if model_metadata else 'None'}")
            
            # Get model version - try multiple keys
            model_version = model_metadata.get("model_id") or model_metadata.get("repo_id") or "unknown"
            logger.info(f"Model version extracted: {model_version}")
            
            # Build full text from recognized lines
            full_text = "\n".join(line.text for line in lines if hasattr(line, 'text'))
            
            # Detect language via external service
            lang_detections = await self._detect(full_text)
            
            # Extract primary detected language (highest confidence)
            detected_lang = None
            if lang_detections:
                detected_lang = max(lang_detections.items(), key=lambda x: x[1])[0]
            logger.info(
                f"Language detection complete: detected={detected_lang}, "
                f"confidences={lang_detections}"
            )
            
            # Save HTR results
            text_id = await self.db.save_htr_results(
                doc_id=doc_id,
                pic_id=pic_id,
                lines=lines,
                user_chosen_language=self.language,
                detected_language_code=detected_lang,
                model_ver=model_version,
                confidence_score=confidence,
                model_details=model_metadata,
                text_origin="HTR",
                inference_mode=self.mode
            )
            
            # Save detected languages to Text_Language_Detections table
            if lang_detections:
                await self.db.save_detected_languages(text_id, lang_detections)
                logger.info(f"Saved {len(lang_detections)} language detections for text_id={text_id}")
            
            # Generate and upload visualization
            segments = metrics.get('segments', [])
            boxed_img = self.processor.generate_visualization(
                preprocessed_img if preprocess_method != "none" else img,
                lines,
                segments
            )
            boxed_key = self.storage.upload_boxed_image(boxed_img, file_hash)
            await self.db.update_boxed_image_path(pic_id, boxed_key)
            await self.db.update_status(doc_id, "Completed", "Finished", text_id=text_id)
            
            elapsed = (time.time() - start_time) * 1000
            
            # For API response, convert datetime to ISO string
            response_metadata = sanitize_for_json(metadata, preserve_datetime=False)
            
            result = {
                "status": "success",
                "text": full_text,
                "confidence": confidence,
                "hash": file_hash,
                "storage_key": storage_key,
                "preprocessed_storage_key": preprocessed_storage_key,
                "boxed_image_key": boxed_key,
                "doc_id": doc_id,
                "text_id": text_id,
                "regions_detected": len(set(
                    l.segment_id for l in lines
                    if hasattr(l, 'segment_id') and l.segment_id
                )),
                "lines": [
                    {
                        "text": l.text if hasattr(l, 'text') else "",
                        "confidence": l.recognition_confidence if hasattr(l, 'recognition_confidence') else 0.0,
                        "bbox": l.bbox if hasattr(l, 'bbox') else None,
                        "orientation": l.orientation if hasattr(l, 'orientation') else "upright",
                        "segment_id": l.segment_id if hasattr(l, 'segment_id') else None,
                    }
                    for l in lines
                ],
                "model_version": model_version,
                "language": self.language,
                "inference_mode": self.mode,
                "preprocessing_enabled": preprocess_method != "none",
                "preprocessing_method": preprocess_method,
                "detected_languages": lang_detections,
                "detected_language_code": detected_lang,
                "processing_time_ms": elapsed,
                "image_metadata": response_metadata  # ISO strings for API response
            }
            
            logger.info(
                f"Processed {file_hash}: {len(lines)} lines, "
                f"confidence={confidence:.3f}, time={elapsed:.0f}ms, "
                f"detected_lang={detected_lang}"
            )
            return result
            
        except Exception as e:
            logger.exception(f"HTR processing failed: {e}")
            raise HTRCoreError(f"HTR processing failed: {e}") from e