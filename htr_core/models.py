"""Pydantic data models for HTR Core."""
from typing import List, Optional, Tuple
from enum import Enum
from pydantic import BaseModel, ConfigDict


class TextLineOrientation(str, Enum):
    """RF-DETR text line orientation categories."""
    UPRIGHT = "upright"
    UPSIDE_DOWN = "upside_down"
    ROTATED_CW = "rotated_cw"
    ROTATED_CCW = "rotated_ccw"


class TextRegionCategory(str, Enum):
    """RF-DETR text region / line type categories."""
    TEXT_REGION = "text_region"
    TEXT_LINE_UPRIGHT = "text_line_upright"
    TEXT_LINE_UPSIDE_DOWN = "text_line_upside_down"
    TEXT_LINE_ROTATED_CW = "text_line_rotated_cw"
    TEXT_LINE_ROTATED_CCW = "text_line_rotated_ccw"


class RegionResult(BaseModel):
    """Pydantic model for detected text regions (container polygons from RF-DETR class 1)."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    region_number: int  # reading-order index of this region (1-based)
    category: TextRegionCategory
    coords: List[List[float]]  # Full polygon vertices [[x1,y1], [x2,y2], ...]
    bbox: Tuple[int, int, int, int]  # (xmin, ymin, xmax, ymax)
    confidence: float
    line_count: int = 0  # Number of lines contained in this region


class LineResult(BaseModel):
    """
    Pydantic model for individual line recognition results.

    The parent layout segment (column / block) is stored in `segment_id`.
    Each segment can contain N lines; each line belongs to exactly one segment.
    The segment's polygon is stored in `segment_coords` for visualisation.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    line_number: int  # reading-order index (1-based, across all regions)
    text: str
    bbox: Tuple[int, int, int, int]  # (xmin, ymin, xmax, ymax)
    detection_confidence: float
    recognition_confidence: float

    # FK to Text_Segments.segment_id — the parent column / block.
    # None if the line has no parent region (uses a synthetic fallback segment).
    segment_id: Optional[int] = None

    # Polygon of the parent region (column / block) — used for visualisation.
    # This is the REGION polygon, NOT the line polygon.
    segment_coords: Optional[List[List[float]]] = None

    # Polygon of this individual text line — for accurate boundary reproduction.
    polygon: Optional[List[List[float]]] = None

    orientation: TextLineOrientation = TextLineOrientation.UPRIGHT