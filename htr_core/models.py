"""Pydantic data models for HTR Core."""
from typing import List, Optional, Tuple
from pydantic import BaseModel, ConfigDict


class LineResult(BaseModel):
    """Pydantic model for individual line recognition results."""
    model_config = ConfigDict(arbitrary_types_allowed=True)
    
    line_number: int
    text: str
    bbox: Tuple[int, int, int, int]
    detection_confidence: float
    recognition_confidence: float
    region_id: Optional[str] = None
    polygon: Optional[List[List[float]]] = None