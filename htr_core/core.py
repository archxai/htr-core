import os
import logging
import threading
import time
from typing import List, Optional, Tuple, Dict, Any, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.models.vit.modeling_vit import ViTEmbeddings, ViTPatchEmbeddings
from collections import defaultdict, deque
from pydantic import BaseModel, ConfigDict

# Ensuring RFDETR is available
from rfdetr import RFDETRSeg2XLarge
from .exceptions import HTRInferenceError
from .config import get_language_map
LANGUAGE_MAP = get_language_map()

logger = logging.getLogger("htr_core")

# --- DATA MODELS ---

class LineResult(BaseModel):
    """Result for a single detected text line."""
    model_config = ConfigDict(frozen=True)
    line_number: int
    text: str
    bbox: Tuple[int, int, int, int]  # (xmin, ymin, xmax, ymax)
    detection_confidence: float
    recognition_confidence: float

class SegmentResult(BaseModel):
    """Result for a larger text segment (region) containing multiple lines."""
    model_config = ConfigDict(frozen=True)
    segment_number: int
    text: str
    bbox: Tuple[int, int, int, int]  # (xmin, ymin, xmax, ymax)
    confidence: float

# --- CONSTANTS & GLOBALS ---

DEFAULT_DETECTION_REPO_ID = "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl"
DEFAULT_DETECTION_FILENAME = "checkpoint_best_total.pth"
IMG_HEIGHT = 192
IMG_WIDTH = 1024

_MODEL_CACHE = {"det": None, "rec": {}}
_CACHE_LOCK = threading.Lock()
_EMBEDDINGS_PATCHED = False
_PATCH_LOCK = threading.Lock()

# --- PATCHING & UTILS ---

def _patch_trocr_embeddings() -> None:
    """
    Patches the ViT embeddings to handle non-square images (like text lines)
    by enabling positional encoding interpolation.
    """
    global _EMBEDDINGS_PATCHED
    with _PATCH_LOCK:
        if _EMBEDDINGS_PATCHED: return
        _EMBEDDINGS_PATCHED = True
        original_embeddings_forward = ViTEmbeddings.forward
        def patch_embeddings_forward(self, *args, **kwargs):
            pixel_values = args[0] if args else kwargs.get("pixel_values")
            return self.projection(pixel_values).flatten(2).transpose(1, 2)
        def patch_vit_forward(self, *args, **kwargs):
            kwargs["interpolate_pos_encoding"] = True
            return original_embeddings_forward(self, *args, **kwargs)
        ViTPatchEmbeddings.forward = patch_embeddings_forward
        ViTEmbeddings.forward = patch_vit_forward

def _crop_line(image_np: np.ndarray, polygon: List[List[int]]) -> np.ndarray:
    """Crops a specific line from the image using its polygon mask."""
    contour = np.array(polygon, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0: return np.full((64, 256, 3), 255, dtype=np.uint8)
    cropped = image_np[y:y+h, x:x+w]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [contour - [x, y]], -1, 255, -1, cv2.LINE_AA)
    return np.where(mask[:,:,None] == 255, cropped, 255)

class GraphBasedOrdering:
    """
    Orders detected bounding boxes logically (top-to-bottom, left-to-right)
    using a Directed Acyclic Graph (DAG) to handle skewed or multi-column text.
    """
    def __init__(self, text_direction: str = "lr") -> None:
        self.text_direction = text_direction

    def _get_features(self, line: Union[List[List[int]], Tuple[int, int, int, int]]) -> Dict[str, float]:
        if isinstance(line[0], list):
            coords = np.array(line)
            x_min, y_min = np.min(coords, axis=0)
            x_max, y_max = np.max(coords, axis=0)
        else:
            x_min, y_min, x_max, y_max = line
        return {
            "anchor": (x_min, y_min), "x_min": x_min, "y_min": y_min,
            "x_max": x_max, "y_max": y_max, "width": x_max - x_min, "height": y_max - y_min,
        }

    def _should_precede(self, left: Dict[str, float], right: Dict[str, float]) -> bool:
        # Determine if 'left' should come before 'right'
        vertical_overlap = min(left["y_max"], right["y_max"]) - max(left["y_min"], right["y_min"])
        avg_height = (left["height"] + right["height"]) / 2
        if vertical_overlap > 0.5 * avg_height:
            return left["anchor"][0] < right["anchor"][0] if self.text_direction == "lr" else left["anchor"][0] > right["anchor"][0]
        return left["anchor"][1] < right["anchor"][1]

    def order(self, lines: List) -> List[int]:
        if not lines: return []
        features = [self._get_features(line) for line in lines]
        graph = defaultdict(list)
        in_degree = [0] * len(lines)
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                if self._should_precede(features[i], features[j]):
                    graph[i].append(j); in_degree[j] += 1
                else:
                    graph[j].append(i); in_degree[i] += 1
        queue = deque(index for index, degree in enumerate(in_degree) if degree == 0)
        result = []
        while queue or len(result) < len(lines):
            if not queue:
                remaining = set(range(len(lines))) - set(result)
                node = min(remaining, key=lambda idx: (features[idx]["anchor"][1], features[idx]["anchor"][0]))
            else:
                node = queue.popleft()
            result.append(node)
            for neighbor in graph[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0: queue.append(neighbor)
        return result

# --- MAIN PROCESSOR ---

class HTRStandaloneProcessor:
    def __init__(self, language: str, device: Optional[str] = None, mode: str = "Balanced"):
        lang_lower = language.lower()
        self.language_repo = LANGUAGE_MAP.get(lang_lower, language)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_threshold = 0.15 if mode == "Balanced" else 0.12
        self.orderer = GraphBasedOrdering()
        _patch_trocr_embeddings()
        if self.device == "cpu":            
            torch.set_num_threads(min(32, os.cpu_count() or 1))
            self.batch_size = 1 
        else:
            self.batch_size = 16 
        self._load_models()

    def _load_models(self):
        with _CACHE_LOCK:
            if _MODEL_CACHE["det"] is None:
                logger.info("Loading Detection Model (RFDETR)...")
                weights = hf_hub_download(repo_id=DEFAULT_DETECTION_REPO_ID, filename=DEFAULT_DETECTION_FILENAME)
                model = RFDETRSeg2XLarge(pretrain_weights=str(weights), device=self.device)
                model.optimize_for_inference()
                _MODEL_CACHE["det"] = model
            self.det_model = _MODEL_CACHE["det"]

            if self.language_repo not in _MODEL_CACHE["rec"]:
                logger.info(f"Loading Recognition Model ({self.language_repo})...")
                processor = TrOCRProcessor.from_pretrained(self.language_repo, size={"height": IMG_HEIGHT, "width": IMG_WIDTH})
                model = VisionEncoderDecoderModel.from_pretrained(self.language_repo).to(self.device)
                model.eval()
                _MODEL_CACHE["rec"][self.language_repo] = (model, processor)
            self.rec_model, self.processor = _MODEL_CACHE["rec"][self.language_repo]

    def get_model_metadata(self) -> Dict[str, Any]:
        """Retrieves identifying information about the model from the Hugging Face configuration."""
        if not hasattr(self, 'rec_model'):
            return {"model_version": "unknown", "model_name": "unknown"}
            
        config = self.rec_model.config
        model_id = getattr(config, "_name_or_path", "unknown_model")
        arch = getattr(config, "architectures", ["unknown"])[0]
        tf_version = getattr(config, "transformers_version", "unknown")
        
        return {
            "model_id": model_id,
            "architecture": arch,
            "transformers_version": tf_version,
            "version_string": f"{model_id}@{tf_version}" 
        }

    def generate_visualizations(self, image: Image.Image, segments: List[SegmentResult], lines: List[LineResult]) -> Image.Image:
        """
        Generates a visualization image where segments and lines are drawn as bounding boxes.
        Returns a PIL Image.
        """
        # Convert PIL to OpenCV format
        vis_img = np.array(image.convert("RGB"))
        vis_img = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)

        # Draw Segments (Green)
        for seg in segments:
            x1, y1, x2, y2 = seg.bbox
            cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

        # Draw Lines (Red)
        for line in lines:
            x1, y1, x2, y2 = line.bbox
            cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)

        # Convert back to RGB and PIL
        vis_img = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(vis_img)
    
    
    def process(self, image: Image.Image) -> Tuple[List[SegmentResult], List[LineResult], float, Dict[str, float]]:
        """
        Processes an image:
        1. Detects Segments (class 1) and Lines (class 2+).
        2. Recognizes text for lines using TrOCR.
        3. Aggregates lines into segments based on coordinates.
        """
        total_start = time.perf_counter()
        final_segments: List[SegmentResult] = []
        final_lines: List[LineResult] = []
        
        try:
            image_np = np.asarray(image.convert("RGB"))
            h, w = image_np.shape[:2]

            # 1. DETECTION (RF-DETR)
            det_start = time.perf_counter()
            scale = min(1.0, 1152 / max(h, w))
            det_input = cv2.resize(image_np, (int(w * scale), int(h * scale)))
            det_tensor = torch.from_numpy(det_input).permute(2, 0, 1).float().div(255.0).to(self.device)
            
            detections = self.det_model.predict(det_tensor, threshold=self.conf_threshold)

            # ✅ Safe extraction of class_ids, masks, and scores/confidence
            class_ids_raw = getattr(detections, "class_id", None)
            class_ids = np.asarray(class_ids_raw) if class_ids_raw is not None else np.array([])

            masks_raw = getattr(detections, "mask", None)
            masks = masks_raw  # Keep as-is (could be list, array, or None)

            # Try multiple sources for confidence scores
            confidence = getattr(detections, "confidence", None)
            conf_in_data = None
            if hasattr(detections, "data") and isinstance(getattr(detections, "data", None), dict):
                conf_in_data = detections.data.get("conf", None)

            # Prefer `confidence` if it's an array; fallback to `data["conf"]`
            if confidence is not None and len(confidence) > 0:
                scores = np.asarray(confidence)
            elif conf_in_data is not None and len(conf_in_data) > 0:
                scores = np.asarray(conf_in_data)
            else:
                # Last resort: fallback to 1.0 if class_ids exist
                if len(class_ids) > 0:
                    logger.warning("RF-DETR returned class_ids but no confidence field. Filling scores with 1.0.")
                    scores = np.ones(len(class_ids), dtype=np.float32)
                else:
                    scores = np.array([], dtype=np.float32)

            # Early exit if no detections
            if masks is None or class_ids.size == 0:
                det_end = time.perf_counter()
                return [], [], 0.0, {
                    "total_time": det_end - total_start,
                    "det_time": det_end - total_start,
                    "rec_time": 0.0,
                    "lines_per_sec": 0.0,
                    "avg_conf": 0.0
                }

            # Separate segments (class 1) and lines (class 2+)
            segment_indices = np.where(class_ids == 1)[0]
            line_indices = np.where(class_ids >= 2)[0]

            raw_segments = []
            for i in segment_indices:
                m_resized = cv2.resize(masks[i].astype(np.uint8), (w, h))
                contours, _ = cv2.findContours(m_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    if len(cnt) >= 3:
                        x, y, lw, lh = cv2.boundingRect(cnt)
                        raw_segments.append({"polygon": cnt.squeeze().tolist(), "bbox": (x, y, x + lw, y + lh), "conf": float(scores[i])})

            raw_lines = []
            for i in line_indices:
                m_resized = cv2.resize(masks[i].astype(np.uint8), (w, h))
                contours, _ = cv2.findContours(m_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    if len(cnt) >= 3:
                        x, y, lw, lh = cv2.boundingRect(cnt)
                        raw_lines.append({"polygon": cnt.squeeze().tolist(), "bbox": (x, y, x + lw, y + lh), "conf": float(scores[i])})

            if not raw_lines: 
                det_end = time.perf_counter()
                return [], [], 0.0, {
                    "total_time": det_end - total_start,
                    "det_time": det_end - total_start,
                    "rec_time": 0.0,
                    "lines_per_sec": 0.0,
                    "avg_conf": 0.0
                }

            # Order lines and segments logically
            ordered_line_indices = self.orderer.order([r["bbox"] for r in raw_lines])
            ordered_seg_indices = self.orderer.order([r["bbox"] for r in raw_segments])
            det_end = time.perf_counter()
            det_duration = det_end - det_start

            # 2. RECOGNITION (TrOCR)
            rec_start = time.perf_counter()
            total_lines = len(ordered_line_indices)
            
            with torch.inference_mode():
                for i in range(0, total_lines, self.batch_size):
                    batch_idx_list = ordered_line_indices[i : i + self.batch_size]
                    batch_images = []
                    for idx in batch_idx_list:
                        line_data = raw_lines[idx]
                        cropped = _crop_line(image_np, line_data["polygon"])
                        batch_images.append(Image.fromarray(cropped))
                    
                    inputs = self.processor(batch_images, return_tensors="pt", padding=True).pixel_values.to(self.device)
                    outputs = self.rec_model.generate(inputs, max_new_tokens=128, use_cache=True, return_dict_in_generate=True, output_scores=True)
                    
                    generated_ids = outputs.sequences
                    scores_tuple = outputs.scores
                    texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
                    
                    batch_rec_confidences = []
                    eos_token_id = self.rec_model.config.eos_token_id
                    for b in range(len(texts)):
                        token_probs = []
                        max_steps = min(len(scores_tuple), generated_ids.shape[1] - 1)
                        for t in range(max_steps):
                            token_id = generated_ids[b, t+1]
                            if token_id == eos_token_id: break
                            logits = scores_tuple[t][b]
                            prob = F.softmax(logits, dim=-1)[token_id].item()
                            token_probs.append(prob)
                        batch_rec_confidences.append(float(np.mean(token_probs)) if token_probs else 0.0)

                    for j, text in enumerate(texts):
                        original_idx = batch_idx_list[j]
                        line_meta = raw_lines[original_idx]
                        final_lines.append(LineResult(
                            line_number=j + 1, text=text.strip() if text.strip() else "", 
                            bbox=line_meta["bbox"], detection_confidence=line_meta["conf"],
                            recognition_confidence=batch_rec_confidences[j]
                        ))

            rec_end = time.perf_counter()
            rec_duration = rec_end - rec_start

            # 3. ASSOCIATE LINES TO SEGMENTS
            # Assign lines to segments based on bounding box containment (center point)
            for seg_idx, seg_meta in enumerate(raw_segments):
                sx1, sy1, sx2, sy2 = seg_meta["bbox"]
                segment_text_parts = []
                
                for line_res in final_lines:
                    lx1, ly1, lx2, ly2 = line_res.bbox
                    # Check if the center of the line is inside the segment
                    line_center_x = (lx1 + lx2) / 2
                    line_center_y = (ly1 + ly2) / 2
                    if sx1 <= line_center_x <= sx2 and sy1 <= line_center_y <= sy2:
                        segment_text_parts.append(line_res.text)
                
                if segment_text_parts:
                    final_segments.append(SegmentResult(
                        segment_number=seg_idx + 1,
                        text=" ".join(segment_text_parts),
                        bbox=seg_meta["bbox"],
                        confidence=seg_meta["conf"]
                    ))

            total_end = time.perf_counter()

            metrics = {
                "total_time": total_end - total_start,
                "det_time": det_duration,
                "rec_time": rec_duration,
                "lines_per_sec": len(final_lines) / rec_duration if rec_duration > 0 else 0,
                "avg_conf": np.mean([r.recognition_confidence for r in final_lines]) if final_lines else 0.0
            }

            return final_segments, final_lines, float(metrics["avg_conf"]), metrics

        except Exception as e:
            raise HTRInferenceError(f"Inference failed: {e}")