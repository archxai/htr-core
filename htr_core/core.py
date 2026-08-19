"""
HTR Core Processing Module
==========================
Main orchestrator for Handwritten Text Recognition.
Based on: https://huggingface.co/spaces/Kansallisarkisto/Multicentury-HTR-Demo
"""
import os
import logging
import time
from threading import Lock
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
import cv2

from .models import LineResult
from .segmentation import SegmentImage
from .recognition import TextRecognition
from .processing import crop_line_with_polygon
from .config import get_language_repo_map, get_repo_for_language
from .exceptions import HTRInferenceError

# Get the repo-only map (strings, not dicts)
LANGUAGE_REPO_MAP = get_language_repo_map()

logger = logging.getLogger("htr_core")

DEFAULT_DETECTION_REPO_ID = "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl"
DEFAULT_DETECTION_FILENAME = "checkpoint_best_total.pth"

MODEL_CACHE: Dict[str, Any] = {"det": None, "rec": {}}
CACHE_LOCK = Lock()


class HTRStandaloneProcessor:
    """
    High-performance HTR processor supporting Finnish, Swedish, Estonian, and Latvian.
    """

    def __init__(self, language: str, device: Optional[str] = None, mode: str = "Balanced"):
        lang_lower = language.lower()
        
        # Use get_repo_for_language() to get string repo ID (not dict)
        self.language_repo = get_repo_for_language(language) or lang_lower
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_threshold = 0.15 if mode == "Balanced" else 0.12

        if self.device == "cpu":
            torch.set_num_threads(min(32, os.cpu_count() or 1))

        self._load_models()
        logger.info(f"HTRStandaloneProcessor initialized | Language: {lang_lower} | Repo: {self.language_repo} | Device: {self.device}")

    def _load_models(self) -> None:
        """Load detection and recognition models with caching."""
        with CACHE_LOCK:
            if MODEL_CACHE["det"] is None:
                logger.info("Loading Detection Model (SegmentImage with RF-DETR)...")
                weights = hf_hub_download(repo_id=DEFAULT_DETECTION_REPO_ID, filename=DEFAULT_DETECTION_FILENAME)
                MODEL_CACHE["det"] = SegmentImage(
                    model_path=str(weights), max_size=768, confidence_threshold=self.conf_threshold, device=self.device)
                self.segmenter = MODEL_CACHE["det"]

            if self.language_repo not in MODEL_CACHE["rec"]:
                logger.info(f"Loading Recognition Model ({self.language_repo})...")
                MODEL_CACHE["rec"][self.language_repo] = TextRecognition(model_path=self.language_repo, device=self.device)
                self.recognizer = MODEL_CACHE["rec"][self.language_repo]

            self.segmenter = MODEL_CACHE["det"]
            self.recognizer = MODEL_CACHE["rec"][self.language_repo]

    def process(self, image: Image.Image, merge_lines: bool = True) -> Tuple[List[LineResult], float, Dict[str, float]]:
        """Process an image through the complete HTR pipeline."""
        total_start = time.perf_counter()
        final_lines: List[LineResult] = []

        try:
            image_np = np.asarray(image.convert("RGB"))

            # Line detection
            det_start = time.perf_counter()
            segment_predictions = self.segmenter.get_segmentation(image_np)
            det_end = time.perf_counter()

            if not segment_predictions:
                return [], 0.0, {
                    "total_time": det_end - total_start,
                    "det_time": det_end - det_start,
                    "rec_time": 0.0,
                    "detections": 0
                }

            # Text recognition
            rec_start = time.perf_counter()
            for line_data in segment_predictions:
                cropped = crop_line_with_polygon(image_np, line_data['coords'])
                if cropped is None:
                    continue

                text, conf = self.recognizer.recognize_single_line(Image.fromarray(cropped))

                if text:
                    final_lines.append(LineResult(
                        line_number=len(final_lines) + 1,
                        text=text,
                        bbox=line_data['bbox'],
                        detection_confidence=1.0,
                        recognition_confidence=conf,
                        region_id=line_data.get('region_id', '0'),
                        polygon=line_data['coords']
                    ))

            rec_end = time.perf_counter()
            avg_conf = float(np.mean([l.recognition_confidence for l in final_lines])) if final_lines else 0.0

            return final_lines, avg_conf, {
                "total_time": rec_end - total_start,
                "det_time": det_end - det_start,
                "rec_time": rec_end - rec_start,
                "avg_conf": avg_conf,
                "detections": len(segment_predictions),
                "final_lines": len(final_lines)
            }

        except Exception as e:
            logger.exception(f"Processing failed: {e}")
            raise HTRInferenceError(f"HTR processing failed: {e}")

    def generate_visualization(self, image: Image.Image, lines: List[LineResult]) -> Image.Image:
        """
        Generate visualization with accurate polygon overlays on the original image.
        
        Each detected line is drawn with:
        - Semi-transparent yellow fill inside the polygon
        - Orange outline following the exact polygon shape
        - Line number label at the top-left of the detection
        """
        # Convert PIL Image to OpenCV format (RGB -> BGR)
        vis_img = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        
        # Colors (BGR format for OpenCV)
        FILL_COLOR = (0, 200, 255)      # Yellow fill
        OUTLINE_COLOR = (0, 165, 255)   # Orange outline
        LABEL_BG_COLOR = (0, 165, 255)  # Orange background
        LABEL_TEXT_COLOR = (255, 255, 255)  # White text
        
        for line in lines:
            polygon = line.polygon
            
            if polygon and len(polygon) >= 3:
                # Convert polygon coordinates to numpy array
                try:
                    poly_points = np.array([[int(pt[0]), int(pt[1])] for pt in polygon], dtype=np.int32)
                    
                    # Skip invalid polygons
                    if len(poly_points) < 3:
                        # Fallback to rectangle
                        x1, y1, x2, y2 = line.bbox
                        cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), OUTLINE_COLOR, 2)
                        continue
                    
                    # Draw semi-transparent fill
                    overlay = vis_img.copy()
                    cv2.fillPoly(overlay, [poly_points], FILL_COLOR)
                    cv2.addWeighted(overlay, 0.3, vis_img, 0.7, 0, vis_img)
                    
                    # Draw polygon outline
                    cv2.polylines(vis_img, [poly_points], isClosed=True,
                                 color=OUTLINE_COLOR, thickness=2, lineType=cv2.LINE_AA)
                    
                except (ValueError, TypeError) as e:
                    logger.warning(f"Failed to draw polygon for line {line.line_number}: {e}")
                    # Fallback to rectangle
                    x1, y1, x2, y2 = line.bbox
                    cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), OUTLINE_COLOR, 2)
            else:
                # Fallback to rectangle if no polygon available
                x1, y1, x2, y2 = line.bbox
                cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), OUTLINE_COLOR, 2)
            
            # Add line number label
            x1, y1, x2, y2 = line.bbox
            label = str(line.line_number)
            
            # Get label size for background rectangle
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            
            # Position label at top-left of bounding box
            label_x = int(x1)
            label_y = int(y1)
            
            # Adjust if label would go outside image
            h, w = vis_img.shape[:2]
            if label_y - label_h - 4 < 0:
                label_y = int(y2) + label_h + 4
            
            # Draw background rectangle for label
            cv2.rectangle(
                vis_img,
                (label_x, label_y - label_h - 4),
                (label_x + label_w + 4, label_y),
                LABEL_BG_COLOR,
                -1  # Filled
            )
            
            # Draw label text
            cv2.putText(
                vis_img,
                label,
                (label_x + 2, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                LABEL_TEXT_COLOR,
                1,
                cv2.LINE_AA
            )
        
        # Convert back to RGB for PIL
        return Image.fromarray(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))

    def get_model_metadata(self) -> Dict[str, Any]:
        """Get model metadata for versioning."""
        return self.recognizer.get_model_metadata()


__all__ = ["HTRStandaloneProcessor", "LineResult", "SegmentImage", "TextRecognition", "LANGUAGE_REPO_MAP"]