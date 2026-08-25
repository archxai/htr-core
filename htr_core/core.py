"""htr_core/core.py"""
"""
HTR Core Processing Module
==========================
Main orchestrator for Handwritten Text Recognition.
"""
import os
import logging
import time
from threading import Lock
from typing import List, Optional, Tuple, Dict, Any
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
import cv2

from .models import LineResult, RegionResult
from .segmentation import SegmentImage
from .recognition import TextRecognition
from .processing import crop_line_with_polygon
from .config import (
    get_language_repo_map,
    get_repo_for_language,
    HTR_THREADS,
    HTR_BATCH_SIZE,
    HTR_PARALLEL_LINES,
    HTR_PARALLEL_THRESHOLD,
)
from .exceptions import HTRInferenceError

# Get the repo-only map (strings, not dicts)
LANGUAGE_REPO_MAP = get_language_repo_map()

logger = logging.getLogger("htr_core")

DEFAULT_DETECTION_REPO_ID = "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl"
DEFAULT_DETECTION_FILENAME = "checkpoint_best_total.pth"

MODEL_CACHE: Dict[str, Any] = {"det": None, "rec": {}}
CACHE_LOCK = Lock()

# Thread pool for parallel line recognition
_LINE_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _get_line_executor() -> ThreadPoolExecutor:
    """Get or create the thread pool for parallel line recognition."""
    global _LINE_EXECUTOR
    if _LINE_EXECUTOR is None:
        _LINE_EXECUTOR = ThreadPoolExecutor(
            max_workers=HTR_BATCH_SIZE,
            thread_name_prefix="htr_line_",
        )
    return _LINE_EXECUTOR


class HTRStandaloneProcessor:
    """
    High-performance HTR processor supporting Finnish, Swedish, Estonian, and Latvian.
    """

    def __init__(self, language: str, device: Optional[str] = None, mode: str = "Balanced"):
        lang_lower = language.lower()

        self.language_repo = get_repo_for_language(language) or lang_lower
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_threshold = 0.15 if mode == "Balanced" else 0.12

        # Regions from the last process() call — used by generate_visualization()
        self._last_regions: List[Dict[str, Any]] = []

        # Configure threading for CPU
        if self.device == "cpu":
            torch.set_num_threads(HTR_THREADS)
            cv2.setNumThreads(min(16, os.cpu_count() or 4))
            os.environ["OMP_NUM_THREADS"] = str(HTR_THREADS)
            os.environ["MKL_NUM_THREADS"] = str(HTR_THREADS)

        self._load_models()
        logger.info(
            f"HTRStandaloneProcessor initialized | Language: {lang_lower} | "
            f"Repo: {self.language_repo} | Device: {self.device} | "
            f"Threads: {HTR_THREADS} | Parallel: {HTR_PARALLEL_LINES}"
        )

    def _load_models(self) -> None:
        """Load detection and recognition models with caching."""
        with CACHE_LOCK:
            if MODEL_CACHE["det"] is None:
                logger.info("Loading Detection Model (SegmentImage with RF-DETR)...")
                weights = hf_hub_download(
                    repo_id=DEFAULT_DETECTION_REPO_ID, filename=DEFAULT_DETECTION_FILENAME
                )
                MODEL_CACHE["det"] = SegmentImage(
                    model_path=str(weights),
                    max_size=768,
                    confidence_threshold=self.conf_threshold,
                    device=self.device,
                )
                self.segmenter = MODEL_CACHE["det"]

            if self.language_repo not in MODEL_CACHE["rec"]:
                logger.info(f"Loading Recognition Model ({self.language_repo})...")
                MODEL_CACHE["rec"][self.language_repo] = TextRecognition(
                    model_path=self.language_repo,
                    device=self.device,
                )
                self.recognizer = MODEL_CACHE["rec"][self.language_repo]

            self.segmenter = MODEL_CACHE["det"]
            self.recognizer = MODEL_CACHE["rec"][self.language_repo]

    def process(
        self, image: Image.Image, merge_lines: bool = True
    ) -> Tuple[List[LineResult], float, Dict[str, float]]:
        """
        Process an image through the complete HTR pipeline.

        Returns:
            Tuple of (line_results, avg_confidence, timing_dict).

        The detected regions (columns / blocks) are stored on the instance as
        self._last_regions and consumed by generate_visualization() automatically.
        """
        total_start = time.perf_counter()
        final_lines: List[LineResult] = []

        try:
            image_np = np.asarray(image.convert("RGB"))

            # ── Detection ────────────────────────────────────────────────────
            det_start = time.perf_counter()
            segment_predictions = self.segmenter.get_segmentation(image_np)
            det_end = time.perf_counter()

            if not segment_predictions:
                self._last_regions = []
                return [], 0.0, {
                    "total_time": det_end - total_start,
                    "det_time": det_end - det_start,
                    "rec_time": 0.0,
                    "detections": 0,
                    "regions": 0,
                    "lines": 0,
                }

            # Store regions for visualization
            self._last_regions = segment_predictions.get("regions", [])
            regions = self._last_regions
            lines_raw = segment_predictions.get("lines", [])

            # ── Recognition ──────────────────────────────────────────────────
            rec_start = time.perf_counter()

            line_crops: List[Image.Image] = []
            valid_lines: List[Dict[str, Any]] = []

            for line_data in lines_raw:
                cropped = crop_line_with_polygon(image_np, line_data["coords"])
                if cropped is not None:
                    line_crops.append(Image.fromarray(cropped))
                    valid_lines.append(line_data)

            if HTR_PARALLEL_LINES and len(line_crops) >= HTR_PARALLEL_THRESHOLD:
                executor = _get_line_executor()
                futures = list(
                    executor.map(self.recognizer.recognize_single_line, line_crops)
                )

                for line_data, (text, conf) in zip(valid_lines, futures):
                    if text:
                        final_lines.append(
                            LineResult(
                                line_number=len(final_lines) + 1,
                                text=text,
                                bbox=line_data["bbox"],
                                detection_confidence=1.0,
                                recognition_confidence=conf,
                                segment_id=line_data.get("segment_id"),
                                segment_coords=line_data.get("segment_coords"),
                                polygon=line_data.get("coords"),
                            )
                        )
            else:
                for line_data in valid_lines:
                    cropped = crop_line_with_polygon(image_np, line_data["coords"])
                    if cropped is not None:
                        text, conf = self.recognizer.recognize_single_line(
                            Image.fromarray(cropped)
                        )
                        if text:
                            final_lines.append(
                                LineResult(
                                    line_number=len(final_lines) + 1,
                                    text=text,
                                    bbox=line_data["bbox"],
                                    detection_confidence=1.0,
                                    recognition_confidence=conf,
                                    segment_id=line_data.get("segment_id"),
                                    segment_coords=line_data.get("segment_coords"),
                                    polygon=line_data.get("coords"),
                                )
                            )

            rec_end = time.perf_counter()
            avg_conf = (
                float(np.mean([l.recognition_confidence for l in final_lines]))
                if final_lines
                else 0.0
            )

            return final_lines, avg_conf, {
                "total_time": rec_end - total_start,
                "det_time": det_end - det_start,
                "rec_time": rec_end - rec_start,
                "avg_conf": avg_conf,
                "detections": len(lines_raw),
                "regions": len(regions),
                "lines": len(final_lines),
            }

        except Exception as e:
            logger.exception(f"Processing failed: {e}")
            raise HTRInferenceError(f"HTR processing failed: {e}")

    def generate_visualization(
        self,
        image: Image.Image,
        lines: List[LineResult],
        regions: Optional[List[Dict[str, Any]]] = None,
    ) -> Image.Image:
        """
        Generate a visualisation image showing detected regions and lines.

        Drawing order (bottom to top):
          1. Region polygons (columns / blocks) — faint light green fill,
             medium green thick outline, region number label (e.g. R1).
          2. Line polygons — faint light blue fill, medium blue thin outline,
             line number label (e.g. 1, 2, 3).

        Args:
            image:   The source PIL image.
            lines:   List of LineResult objects from process().
            regions: Optional list of region dicts from segmentation.
                     If omitted, falls back to self._last_regions (set
                     automatically by the preceding process() call).

        Returns:
            PIL Image with overlay annotations.
        """
        vis_img = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        h_img, w_img = vis_img.shape[:2]

        viz_regions = regions if regions is not None else self._last_regions

        # ── Palette (BGR — OpenCV convention) ───────────────────────────────
        #
        #   Region fill  #B4FFC8 — pale mint / light green
        #   Region line  #50C878  — medium emerald green
        #   Line fill    #C8E6FF — pale sky / light blue
        #   Line line    #3C8CFF — medium blue
        #
        REGION_FILL     = (200, 255, 180)   # BGR: pale light green
        REGION_OUTLINE  = ( 80, 200,  50)   # BGR: medium green
        REGION_LABEL_BG = ( 60, 160,  40)   # BGR: dark green
        REGION_LABEL_FG = (255, 255, 255)   # white

        LINE_FILL       = (255, 230, 200)   # BGR: pale light blue
        LINE_OUTLINE    = (255, 140,  60)   # BGR: medium blue
        LINE_LABEL_BG   = (220, 100,  40)   # BGR: dark blue
        LINE_LABEL_FG   = (255, 255, 255)   # white

        # ── Layer 1: Regions (columns / blocks) — drawn underneath ──────────
        for reg in viz_regions:
            coords = reg.get("coords")
            bbox   = reg.get("bbox")
            rnum   = reg.get("region_number", 0)

            poly_points: Optional[np.ndarray] = None

            if coords and len(coords) >= 3:
                try:
                    pts = np.array(
                        [[int(pt[0]), int(pt[1])] for pt in coords], dtype=np.int32
                    )
                    if len(pts) >= 3:
                        poly_points = pts
                except (ValueError, TypeError):
                    poly_points = None

            if poly_points is not None:
                overlay = vis_img.copy()
                cv2.fillPoly(overlay, [poly_points], REGION_FILL)
                cv2.addWeighted(overlay, 0.25, vis_img, 0.75, 0, vis_img)
                cv2.polylines(
                    vis_img,
                    [poly_points],
                    isClosed=True,
                    color=REGION_OUTLINE,
                    thickness=3,
                    lineType=cv2.LINE_AA,
                )
            elif bbox:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(
                    vis_img, (int(x1), int(y1)), (int(x2), int(y2)),
                    REGION_OUTLINE, 3,
                )

            # Region label — top-left of region bbox
            label = f"R{rnum}"
            x1, y1, x2, y2 = (bbox if bbox else (0, 0, 0, 0))
            (lw, lh), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2,
            )

            lx = int(x1) + 4
            ly = int(y1) - 4
            if ly - lh - 6 < 0:
                ly = int(y2) + lh + 6

            cv2.rectangle(
                vis_img,
                (lx, ly - lh - 6),
                (lx + lw + 6, ly),
                REGION_LABEL_BG,
                -1,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis_img,
                label,
                (lx + 3, ly - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                REGION_LABEL_FG,
                2,
                cv2.LINE_AA,
            )

        # ── Layer 2: Lines (individual text lines) — drawn on top ───────────
        for line in lines:
            polygon = line.polygon
            x1, y1, x2, y2 = line.bbox

            poly_points: Optional[np.ndarray] = None

            if polygon and len(polygon) >= 3:
                try:
                    pts = np.array(
                        [[int(pt[0]), int(pt[1])] for pt in polygon], dtype=np.int32,
                    )
                    if len(pts) >= 3:
                        poly_points = pts
                except (ValueError, TypeError):
                    poly_points = None

            if poly_points is not None:
                overlay = vis_img.copy()
                cv2.fillPoly(overlay, [poly_points], LINE_FILL)
                cv2.addWeighted(overlay, 0.30, vis_img, 0.70, 0, vis_img)
                cv2.polylines(
                    vis_img,
                    [poly_points],
                    isClosed=True,
                    color=LINE_OUTLINE,
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
            else:
                cv2.rectangle(
                    vis_img,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    LINE_OUTLINE,
                    1,
                )

            # Line number label — bottom-right of line bbox
            label = str(line.line_number)
            (lw, lh), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1,
            )

            lx = min(int(x2) - lw - 2, w_img - lw - 4)
            ly = int(y2) + lh + 2
            if ly + lh + 4 > h_img:
                ly = int(y1) - 4

            cv2.rectangle(
                vis_img,
                (lx, ly),
                (lx + lw + 4, ly - lh - 4),
                LINE_LABEL_BG,
                -1,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis_img,
                label,
                (lx + 2, ly - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                LINE_LABEL_FG,
                1,
                cv2.LINE_AA,
            )

        return Image.fromarray(cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB))

    def get_model_metadata(self) -> Dict[str, Any]:
        """Get model metadata for versioning."""
        return self.recognizer.get_model_metadata()


__all__ = [
    "HTRStandaloneProcessor",
    "LineResult",
    "RegionResult",
    "SegmentImage",
    "TextRecognition",
    "LANGUAGE_REPO_MAP",
]