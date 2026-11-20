# htr_core/models.py
"""Result models for one processed page (built from nafrec output, see engine.py)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict

# Text_Segments.category for regions. nafrec names every region "paragraph"
# (detected or not), so the category can't be more specific than this.
REGION_CATEGORY = "text_region"


class RegionResult(BaseModel):
    """A text region in reading order (one Text_Segments row)."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    region_number: int                         # 1-based, reading order
    category: str = REGION_CATEGORY
    name: Optional[str] = None                 # nafrec region name ("paragraph")
    polygon: Optional[List[List[float]]] = None
    bbox: Optional[Tuple[float, float, float, float]] = None   # (xmin, ymin, xmax, ymax)
    detection_confidence: Optional[float] = None  # None for the synthetic full-page region
    is_full_page_fallback: bool = False        # nafrec found no regions: whole page = one region
    line_count: int = 0


class LineResult(BaseModel):
    """
    A recognized text line (one Text_Lines row).

    recognition_confidence: text recognition confidence (TrOCR / PP-OCR), [0, 1]
    detection_confidence:   line detection confidence (RF-DETR / Paddle), [0, 1]
    orientation:            always None: nafrec does not report line orientation
    script / script_confidence: "latin" / "cyrillic" when nafrec ran script
                            classification (both a latin and a cyrillic model configured)
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    line_number: int
    text: str
    bbox: Tuple[int, int, int, int]
    recognition_confidence: Optional[float] = None
    detection_confidence: Optional[float] = None
    segment_id: Optional[str] = None           # region_number of the parent region, as str
    polygon: Optional[List[List[float]]] = None
    orientation: Optional[str] = None
    region_bbox: Optional[Tuple[float, float, float, float]] = None
    region_polygon: Optional[List[List[float]]] = None
    script: Optional[str] = None
    script_confidence: Optional[float] = None

    @property
    def confidence(self) -> Optional[float]:
        """Alias for recognition_confidence for backward compatibility."""
        return self.recognition_confidence


class PageResult(BaseModel):
    """Everything htr-core keeps from one nafrec run."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    lines: List[LineResult] = []
    regions: List[RegionResult] = []
    confidence: Optional[float] = None         # mean recognition confidence of `lines`
    language: Optional[str] = None             # nafrec (py3langid) language, ISO 639-1
    model_version: str = "unknown"             # recognition model(s) actually used
    model_details: Dict[str, Any] = {}         # -> Texts.model_details

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)
