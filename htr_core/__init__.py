"""
HTR Core Package
================
High-performance Core engine for Handwritten Text Recognition using RF-DETR and TrOCR.
"""
from .core import HTRStandaloneProcessor
from .models import LineResult
from .config import LANGUAGE_MAP

__all__ = ["HTRStandaloneProcessor", "LineResult", "LANGUAGE_MAP"]