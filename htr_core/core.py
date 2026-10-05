# htr_core/core.py
from __future__ import annotations
import os, time
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple
import cv2, numpy as np, torch
from PIL import Image
from huggingface_hub import hf_hub_download
from .config import DEFAULT_DETECTION_FILENAME, DEFAULT_DETECTION_REPO_ID, get_language_config
from .models import LineResult
from .processing import crop_line_with_polygon
from .recognition_backends import create_backend
from .segmentation import SegmentImage

_DET: Dict[str, Any] = {}
_LOCK = Lock()


class HTRStandaloneProcessor:
    def __init__(self, language: str, device: Optional[str] = None, mode='Balanced'):
        self.language = language.lower()
        self.spec = get_language_config(language)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.mode = mode
        self.threshold = {'Fast': .18, 'Balanced': .15, 'Accurate': .12}.get(mode, .15)
        
        if self.device == 'cpu':
            torch.set_num_threads(min(32, os.cpu_count() or 1))
        
        self.segmenter = self._segmenter()
        self.recognizer = create_backend(self.spec, self.device)
    
    def _segmenter(self):
        key = f'{self.device}:{self.threshold}'
        with _LOCK:
            if key not in _DET:
                weights = hf_hub_download(
                    repo_id=DEFAULT_DETECTION_REPO_ID,
                    filename=DEFAULT_DETECTION_FILENAME
                )
                _DET[key] = SegmentImage(
                    str(weights),
                    max_size=768,
                    confidence_threshold=self.threshold,
                    device=self.device
                )
            return _DET[key]
    
    async def process_async(self, image: Image.Image, merge_lines=True) -> Tuple[List[LineResult], float, Dict[str, Any]]:
        """
        Process image through HTR pipeline.
        
        Returns:
            Tuple of (lines, avg_confidence, metrics_dict)
            - lines: List of LineResult objects
            - avg_confidence: Average recognition confidence
            - metrics_dict: Performance metrics (total_time, det_time, rec_time, detections, final_lines)
        """
        start = time.perf_counter()
        arr = np.asarray(image.convert('RGB'))
        
        # Time detection
        d0 = time.perf_counter()
        seg_result = self.segmenter.get_segmentation(arr)
        d1 = time.perf_counter()
        
        # Extract the lines list properly
        if seg_result is None:
            return [], 0.0, {
                'total_time': 0,
                'det_time': 0,
                'rec_time': 0,
                'detections': 0,
                'final_lines': 0
            }
        
        lines_data = seg_result.get('lines', [])
        
        # Crop line regions from image
        crops = []
        valid_lines = []
        for row in lines_data:
            crop = crop_line_with_polygon(arr, row['coords'])
            if crop is not None:
                crops.append(Image.fromarray(crop))
                valid_lines.append(row)
        
        # Time recognition
        r0 = time.perf_counter()
        recognized = await self.recognizer.recognize_batch(crops)
        r1 = time.perf_counter()
        
        # Build line results
        lines = []
        for row, result in zip(valid_lines, recognized):
            if result.text:
                lines.append(LineResult(
                    line_number=len(lines) + 1,
                    text=result.text,
                    bbox=tuple(row['bbox']),
                    detection_confidence=float(row.get('confidence', 1)),
                    recognition_confidence=result.confidence,
                    region_id=str(row.get('segment_id', '0')),
                    polygon=row.get('coords'),
                    orientation=row.get('orientation', 'upright'),
                    region_bbox=tuple(row.get('region_bbox')) if row.get('region_bbox') else None,
                    region_polygon=row.get('segment_coords'),
                ))
        
        avg = float(np.mean([x.recognition_confidence for x in lines])) if lines else 0.0
        
        metrics = {
            'total_time': r1 - start,
            'det_time': d1 - d0,
            'rec_time': r1 - r0,
            'detections': len(lines_data),
            'final_lines': len(lines),
            'crops_processed': len(crops),
            'avg_confidence': avg,
        }
        
        return lines, avg, metrics
    
    def generate_visualization(self, image, lines):
        canvas = cv2.cvtColor(np.array(image.convert('RGB')), cv2.COLOR_RGB2BGR)
        for line in lines:
            pts = np.asarray(line.polygon or [], dtype=np.int32)
            if len(pts) >= 3:
                cv2.polylines(canvas, [pts], True, (0, 165, 255), 2, cv2.LINE_AA)
            else:
                x1, y1, x2, y2 = line.bbox
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 165, 255), 2)
        return Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    
    def get_model_metadata(self):
        return self.recognizer.get_model_metadata()
    
    async def close(self):
        await self.recognizer.close()