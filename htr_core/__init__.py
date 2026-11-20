"""
HTR Core Package
================
Handwritten Text Recognition service for ArchXAI. Inference (text region and
line detection, script classification, text recognition, reading order) is
done by nafrec; htr-core adds preprocessing, language detection, storage and
the db-core database records.
"""
from .config import LANGUAGE_MAP
from .models import LineResult, PageResult, RegionResult

__all__ = ["LANGUAGE_MAP", "LineResult", "PageResult", "RegionResult"]
