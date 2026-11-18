# htr_core/image_metadata.py
"""
Image file metadata for db-core's Pictures_Metadata table.

nafrec only reports the image width and height, so all file / EXIF metadata is
extracted here, from the ORIGINAL uploaded bytes (not from the RGB-converted
image, which has lost its format, mode and EXIF).

Values are returned in the Python types asyncpg needs for the db-core columns
(datetime for TIMESTAMPTZ, int for INTEGER, JSON text for JSONB).
"""
from __future__ import annotations

import io
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image
from PIL.ExifTags import IFD, TAGS

logger = logging.getLogger(__name__)

MIME_TYPES = {
    'JPEG': 'image/jpeg', 'JPG': 'image/jpeg', 'MPO': 'image/jpeg', 'PNG': 'image/png',
    'GIF': 'image/gif', 'TIFF': 'image/tiff', 'BMP': 'image/bmp', 'WEBP': 'image/webp',
    'JPEG2000': 'image/jp2',
}

# Bits per pixel by PIL mode (same convention htr-core used before)
MODE_BIT_DEPTH = {
    '1': 1, 'L': 8, 'LA': 16, 'P': 8, 'PA': 16,
    'RGB': 24, 'RGBX': 32, 'RGBA': 32, 'CMYK': 32,
    'YCbCr': 24, 'LAB': 24, 'HSV': 24, 'I': 32, 'I;16': 16, 'F': 32,
}

EXIF_RESOLUTION_UNIT_MAP = {1: 'none', 2: 'inch', 3: 'cm', 4: 'mm', 5: 'um'}

# EXIF tags
TAG_MAKE, TAG_MODEL, TAG_ORIENTATION = 271, 272, 274
TAG_X_RES, TAG_Y_RES, TAG_RES_UNIT = 282, 283, 296
TAG_SOFTWARE, TAG_DATETIME = 305, 306
TAG_DATETIME_ORIGINAL = 36867

# libjpeg's standard luminance quantization table (quality 50)
_STD_LUMINANCE_QTABLE = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]

MAX_STRING_LENGTH = 10000


# =============================================================================
# Sanitizing
# =============================================================================

def datetime_to_str(value: Any) -> Optional[str]:
    """datetime -> ISO 8601 string (for JSON API responses)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return str(value)


def sanitize_for_json(value: Any, max_length: int = MAX_STRING_LENGTH,
                      preserve_datetime: bool = True) -> Any:
    """
    Recursively make a value safe for PostgreSQL / JSON: removes NUL bytes and
    control characters, decodes bytes, drops NaN/inf and empty containers.
    datetime objects are kept as-is when preserve_datetime (asyncpg needs them).
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        if preserve_datetime:
            return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return datetime_to_str(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, bytes):
        try:
            return value.replace(b'\x00', b'').decode('utf-8', errors='replace')[:max_length]
        except Exception:
            return None
    if isinstance(value, str):
        cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', value)
        return cleaned.strip()[:max_length] or None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return None if value != value or value in (float('inf'), float('-inf')) else value
    if isinstance(value, (list, tuple)):
        result = [s for s in (sanitize_for_json(v, max_length, preserve_datetime) for v in value)
                  if s is not None]
        return result or None
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            key = sanitize_for_json(k, max_length, preserve_datetime)
            if isinstance(key, str):
                sanitized = sanitize_for_json(v, max_length, preserve_datetime)
                if sanitized is not None:
                    result[key] = sanitized
        return result or None
    # IFDRational and other numeric-like objects
    try:
        return sanitize_for_json(float(value), max_length, preserve_datetime)
    except (TypeError, ValueError):
        pass
    try:
        return sanitize_for_json(str(value), max_length, preserve_datetime)
    except Exception:
        return None


def _as_str(value: Any, max_length: int) -> Optional[str]:
    clean = sanitize_for_json(value, preserve_datetime=False)
    return str(clean)[:max_length] if clean is not None else None


def _as_int(value: Any) -> Optional[int]:
    try:
        if isinstance(value, tuple) and len(value) == 2:  # (numerator, denominator)
            value = value[0] / value[1]
        number = float(value)
        return int(round(number)) if number == number else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _parse_exif_datetime(value: Any) -> Optional[datetime]:
    """EXIF "YYYY:MM:DD HH:MM:SS" -> timezone-aware datetime (UTC, EXIF has no zone)."""
    text = _as_str(value, 64)
    if not text:
        return None
    try:
        return datetime.strptime(text[:19], "%Y:%m:%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        logger.debug("Failed to parse EXIF datetime: %s", text)
        return None


# =============================================================================
# JPEG quality
# =============================================================================

def estimate_jpeg_quality(img: Image.Image) -> Optional[int]:
    """
    Estimate the JPEG quality (1-100) from the luminance quantization table, by
    comparing it with libjpeg's standard table. Exact for files written with the
    standard tables (libjpeg, Pillow, most scanners and editors), approximate for
    custom tables. Order-independent (uses the table sum). None if not a JPEG.
    """
    qtables = getattr(img, "quantization", None)
    if not qtables:
        return None
    table = qtables.get(0) or next(iter(qtables.values()))
    if not table or len(table) != 64:
        return None
    if all(v == 1 for v in table):
        return 100
    scale = 100.0 * sum(table) / sum(_STD_LUMINANCE_QTABLE)
    if scale <= 0:
        return None
    quality = (200.0 - scale) / 2.0 if scale <= 100 else 5000.0 / scale
    return max(1, min(100, int(round(quality))))


# =============================================================================
# Extraction
# =============================================================================

def extract_metadata_from_bytes(image_bytes: bytes,
                                original_filename: Optional[str] = None) -> Dict[str, Any]:
    """Extract Pictures_Metadata fields from the original image file bytes."""
    extension = None
    if original_filename:
        ext = Path(original_filename).suffix.lower()
        extension = ext.lstrip(".") or None

    meta: Dict[str, Any] = {
        "file_size_bytes": len(image_bytes) if image_bytes else None,
        "original_filename": _as_str(original_filename, 500),
        "original_extension": _as_str(extension, 20),
    }

    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Exception as e:
        logger.warning("Could not open image for metadata extraction: %s", e)
        return meta

    format_str = img.format or "UNKNOWN"
    color_mode = img.mode
    compression_type = format_str
    tiff_compression = img.info.get("compression")
    if isinstance(tiff_compression, str) and tiff_compression not in ("raw", ""):
        compression_type = f"{format_str} ({tiff_compression})"

    meta.update({
        "image_width": img.size[0],
        "image_height": img.size[1],
        "mime_type": MIME_TYPES.get(format_str.upper(), "application/octet-stream"),
        "color_mode": color_mode[:20],
        "bit_depth": MODE_BIT_DEPTH.get(color_mode),
        "has_alpha": color_mode in ("RGBA", "LA", "PA") or "transparency" in img.info,
        "compression_type": compression_type[:50],
        "compression_quality": estimate_jpeg_quality(img) if format_str in ("JPEG", "MPO") else None,
    })

    # Fall back to file-level DPI when there is no EXIF resolution (PNG pHYs, JFIF, TIFF)
    dpi = img.info.get("dpi")

    try:
        exif = img.getexif()
        merged: Dict[int, Any] = dict(exif.items()) if exif else {}
        try:
            merged.update(exif.get_ifd(IFD.Exif))  # DateTimeOriginal etc.
        except Exception:
            pass

        if merged:
            raw = {}
            for tag_id, value in merged.items():
                if isinstance(value, dict):  # nested IFD pointers
                    continue
                clean = sanitize_for_json(value, preserve_datetime=False)
                if clean is not None:
                    raw[TAGS.get(tag_id, str(tag_id))[:100]] = clean
            # JSON text: asyncpg sends str for JSONB columns
            meta["raw_exif_data"] = json.dumps(raw, ensure_ascii=False) if raw else None

        meta["exif_make"] = _as_str(merged.get(TAG_MAKE), 100)
        meta["exif_model"] = _as_str(merged.get(TAG_MODEL), 100)
        meta["exif_software"] = _as_str(merged.get(TAG_SOFTWARE), 100)
        # "Date/time taken": DateTimeOriginal, else the file DateTime
        meta["exif_datetime"] = (_parse_exif_datetime(merged.get(TAG_DATETIME_ORIGINAL))
                                 or _parse_exif_datetime(merged.get(TAG_DATETIME)))
        orientation = _as_int(merged.get(TAG_ORIENTATION))
        meta["exif_orientation"] = orientation if orientation and 1 <= orientation <= 8 else None
        meta["exif_x_resolution"] = _as_int(merged.get(TAG_X_RES))
        meta["exif_y_resolution"] = _as_int(merged.get(TAG_Y_RES))
        unit = _as_int(merged.get(TAG_RES_UNIT))
        meta["exif_resolution_unit"] = EXIF_RESOLUTION_UNIT_MAP.get(unit) if unit else None
    except Exception as e:
        logger.debug("EXIF extraction failed: %s", e)

    if meta.get("exif_x_resolution") is None and dpi:
        meta["exif_x_resolution"] = _as_int(dpi[0])
        meta["exif_y_resolution"] = _as_int(dpi[1])
        meta["exif_resolution_unit"] = meta.get("exif_resolution_unit") or "inch"

    return meta
