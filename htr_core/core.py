"""
HTR Core Processing Module
==========================
Flow:
1. Detect all line bounding boxes (RF-DETR)
2. Optionally merge overlapping bounding boxes into complete lines
3. Run HTR on merged line segments
"""
import os
import logging
import time
from threading import Lock
from typing import List, Optional, Tuple, Dict, Any
import base64
import io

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

from rfdetr import RFDETRSeg2XLarge
from .exceptions import HTRInferenceError
from .config import get_language_map

LANGUAGE_MAP = get_language_map()
logger = logging.getLogger("htr_core")

# --- IMAGE ENHANCEMENT SERVICE CONFIG ---
IMAGE_ENHANCE_URL = os.getenv(
    "IMAGE_ENHANCE_URL",
    "http://image-enhance-archxai/enhance"
)
IMAGE_ENHANCE_URL_ALL = os.getenv(
    "IMAGE_ENHANCE_URL_ALL",
    "http://image-enhance-archxai/enhance/all"
)
IMAGE_ENHANCE_TIMEOUT = float(os.getenv("IMAGE_ENHANCE_TIMEOUT", "10.0"))

# --- LINE MERGING CONFIG ---
LINE_OVERLAP_THRESHOLD = float(os.getenv("LINE_OVERLAP_THRESHOLD", "0.8"))

# --- DATA MODELS ---

class LineResult(BaseModel):
    """Result for a single detected text line."""
    model_config = ConfigDict(frozen=True)
    line_number: int
    text: str
    bbox: Tuple[int, int, int, int]
    detection_confidence: float
    recognition_confidence: float

# --- CONSTANTS ---

DEFAULT_DETECTION_REPO_ID = "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl"
DEFAULT_DETECTION_FILENAME = "checkpoint_best_total.pth"
IMG_HEIGHT = 192
IMG_WIDTH = 1024
CONFIDENCE_RETRY_THRESHOLD = 0.7

CLASS_ID_TEXT_REGION = 1
CLASS_ID_UPRIGHT = 2

MODEL_CACHE = {"det": None, "rec": {}}
CACHE_LOCK = Lock()
EMBEDDINGS_PATCHED = False
PATCH_LOCK = Lock()

# --- PATCHING ---

def _patch_trocr_embeddings() -> None:
    global EMBEDDINGS_PATCHED
    with PATCH_LOCK:
        if EMBEDDINGS_PATCHED:
            return
        EMBEDDINGS_PATCHED = True

        original_forward = ViTEmbeddings.forward

        def patched_forward(self, *args, **kwargs):
            kwargs["interpolate_pos_encoding"] = True
            return original_forward(self, *args, **kwargs)

        def patch_projection(self, pixel_values):
            return self.projection(pixel_values).flatten(2).transpose(1, 2)

        ViTEmbeddings.forward = patched_forward
        ViTPatchEmbeddings.forward = patch_projection

# --- IMAGE UTILS ---

def _image_to_base64(image_np: np.ndarray) -> str:
    pil_image = Image.fromarray(image_np)
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def _base64_to_image(base64_str: str) -> np.ndarray:
    image_bytes = base64.b64decode(base64_str)
    image = Image.open(io.BytesIO(image_bytes))
    return np.array(image.convert("RGB"))

def _enhance_line_image_all_methods(image_np: np.ndarray) -> Dict[str, np.ndarray]:
    import httpx
    
    try:
        image_base64 = _image_to_base64(image_np)
        
        with httpx.Client(timeout=IMAGE_ENHANCE_TIMEOUT) as client:
            response = client.post(
                IMAGE_ENHANCE_URL_ALL,
                json={"image_base64": image_base64, "return_base64": True}
            )
            response.raise_for_status()
            
            result = response.json()
            enhanced_images = {}
            
            for method_result in result["methods"]:
                if method_result["success"] and method_result["enhanced_base64"]:
                    enhanced_images[method_result["method"]] = _base64_to_image(
                        method_result["enhanced_base64"]
                    )
            
            return enhanced_images
            
    except Exception as e:
        logger.warning(f"Image enhance API unavailable ({e}), returning empty dict")
        return {}

# --- LINE MERGING UTILS ---

def _calculate_overlap_ratio(
    box1: Tuple[int, int, int, int], 
    box2: Tuple[int, int, int, int]
) -> Tuple[float, float]:
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0, 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    return intersection / area1 if area1 > 0 else 0.0, intersection / area2 if area2 > 0 else 0.0


def merge_overlapping_lines(lines: List[Dict], overlap_threshold: float = 0.8) -> List[Dict]:
    if not lines or len(lines) == 1:
        return lines
    
    n = len(lines)
    parent = list(range(n))
    rank = [0] * n
    
    def find(x: int) -> int:
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    
    def union(x: int, y: int):
        px, py = find(x), find(y)
        if px == py:
            return
        if rank[px] < rank[py]:
            px, py = py, px
        parent[py] = px
        if rank[px] == rank[py]:
            rank[px] += 1
    
    for i in range(n):
        for j in range(i + 1, n):
            ratio_i_in_j, ratio_j_in_i = _calculate_overlap_ratio(lines[i]["bbox"], lines[j]["bbox"])
            if ratio_i_in_j >= overlap_threshold or ratio_j_in_i >= overlap_threshold:
                union(i, j)
    
    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    
    merged_lines = []
    
    for group_idx, line_indices in groups.items():
        if not line_indices:
            continue
        
        if len(line_indices) == 1:
            merged_lines.append({
                "bbox": lines[line_indices[0]]["bbox"],
                "conf": lines[line_indices[0]]["conf"],
                "original_indices": line_indices,
                "polygon": lines[line_indices[0]].get("polygon", [])
            })
            continue
        
        bboxes = [lines[i]["bbox"] for i in line_indices]
        all_polygons = [lines[i].get("polygon", []) for i in line_indices]
        
        merged_bbox = (
            min(b[0] for b in bboxes),
            min(b[1] for b in bboxes),
            max(b[2] for b in bboxes),
            max(b[3] for b in bboxes)
        )
        
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in bboxes]
        total_area = sum(areas)
        merged_conf = sum(
            lines[line_indices[i]]["conf"] * areas[i] / total_area
            for i in range(len(line_indices))
        )
        
        merged_lines.append({
            "bbox": merged_bbox,
            "conf": merged_conf,
            "original_indices": line_indices,
            "polygon": all_polygons
        })
    
    merged_lines.sort(key=lambda l: (l["bbox"][1], l["bbox"][0]))
    
    return merged_lines


def _crop_line_region(image_np: np.ndarray, bbox: Tuple[int, int, int, int], polygons: List) -> np.ndarray:
    h, w = image_np.shape[:2]
    x, y, bw, bh = bbox
    
    if bw <= 0 or bh <= 0:
        return np.full((64, 256, 3), 255, dtype=np.uint8)
    
    crop_x1 = max(0, x)
    crop_y1 = max(0, y)
    crop_x2 = min(w, x + bw)
    crop_y2 = min(h, y + bh)
    
    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return np.full((64, 256, 3), 255, dtype=np.uint8)
    
    try:
        cropped = image_np[crop_y1:crop_y2, crop_x1:crop_x2]
    except Exception:
        return np.full((64, 256, 3), 255, dtype=np.uint8)
    
    if cropped.size == 0 or cropped.ndim != 3:
        return np.full((64, 256, 3), 255, dtype=np.uint8)
    
    actual_h, actual_w = cropped.shape[:2]
    
    if not polygons:
        return cropped
    
    mask = np.zeros((actual_h, actual_w), dtype=np.uint8)
    
    for poly in polygons:
        if not poly:
            continue
        
        try:
            contour = np.array(poly, dtype=np.int32)
            if len(contour) < 3:
                continue
            
            translated = contour - [crop_x1, crop_y1]
            translated = np.clip(translated, [0, 0], [actual_w - 1, actual_h - 1])
            
            cv2.drawContours(mask, [translated], -1, 255, -1, cv2.LINE_AA)
        except Exception as e:
            logger.warning(f"Failed to process polygon: {e}")
            continue
    
    if mask.shape != (actual_h, actual_w):
        return cropped
    
    cropped = np.where(mask[:, :, None] == 255, cropped, 255)
    
    return cropped


class GraphBasedOrdering:
    def __init__(self, text_direction: str = "lr") -> None:
        self.text_direction = text_direction

    def _get_features(self, line: Tuple[int, int, int, int]) -> Dict[str, float]:
        x_min, y_min, x_max, y_max = line
        return {
            "anchor": (x_min, y_min),
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
            "width": x_max - x_min,
            "height": y_max - y_min,
        }

    def _should_precede(self, left: Dict[str, float], right: Dict[str, float]) -> bool:
        vertical_overlap = min(left["y_max"], right["y_max"]) - max(left["y_min"], right["y_min"])
        avg_height = (left["height"] + right["height"]) / 2
        if vertical_overlap > 0.5 * avg_height:
            return left["anchor"][0] < right["anchor"][0] if self.text_direction == "lr" else left["anchor"][0] > right["anchor"][0]
        return left["anchor"][1] < right["anchor"][1]

    def order(self, lines: List[Tuple[int, int, int, int]]) -> List[int]:
        if not lines:
            return []
        features = [self._get_features(line) for line in lines]
        graph = defaultdict(list)
        in_degree = [0] * len(lines)

        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                if self._should_precede(features[i], features[j]):
                    graph[i].append(j)
                    in_degree[j] += 1
                else:
                    graph[j].append(i)
                    in_degree[i] += 1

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
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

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
        
        logger.info(f"HTRStandaloneProcessor initialized | "
                   f"Line overlap threshold: {LINE_OVERLAP_THRESHOLD}")

    def _load_models(self):
        with CACHE_LOCK:
            if MODEL_CACHE["det"] is None:
                logger.info("Loading Detection Model (RF-DETR)...")
                weights = hf_hub_download(repo_id=DEFAULT_DETECTION_REPO_ID, filename=DEFAULT_DETECTION_FILENAME)
                model = RFDETRSeg2XLarge(pretrain_weights=str(weights), device=self.device)
                model.optimize_for_inference()
                MODEL_CACHE["det"] = model
            self.det_model = MODEL_CACHE["det"]

            if self.language_repo not in MODEL_CACHE["rec"]:
                logger.info(f"Loading Recognition Model ({self.language_repo})...")
                processor = TrOCRProcessor.from_pretrained(self.language_repo, size={"height": IMG_HEIGHT, "width": IMG_WIDTH})
                model = VisionEncoderDecoderModel.from_pretrained(self.language_repo).to(self.device)
                model.eval()
                MODEL_CACHE["rec"][self.language_repo] = (model, processor)
            self.rec_model, self.processor = MODEL_CACHE["rec"][self.language_repo]

    def _recognize_single_line(self, image: Image.Image) -> Tuple[str, float]:
        inputs = self.processor([image], return_tensors="pt").pixel_values.to(self.device)
        outputs = self.rec_model.generate(
            inputs,
            max_new_tokens=128,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=True
        )

        generated_ids = outputs.sequences[0]
        scores_tuple = outputs.scores

        text = self.processor.batch_decode([generated_ids], skip_special_tokens=True)[0]
        
        stripped_text = text.strip()
        if not stripped_text:
            return "", 0.0

        eos_token_id = self.rec_model.config.eos_token_id
        token_probs = []
        max_steps = min(len(scores_tuple), len(generated_ids) - 1)

        for t in range(max_steps):
            token_id = generated_ids[t + 1]
            if token_id == eos_token_id:
                break
            logits = scores_tuple[t][0]
            prob = F.softmax(logits, dim=-1)[token_id].item()
            token_probs.append(prob)

        confidence = float(np.mean(token_probs)) if token_probs else 0.0
        return stripped_text, confidence

    def get_model_metadata(self) -> Dict[str, Any]:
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

    def generate_visualizations(self, image: Image.Image, lines: List[LineResult]) -> Image.Image:
        vis_img = np.array(image.convert("RGB"))
        vis_img = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)

        for line in lines:
            x1, y1, x2, y2 = line.bbox
            cv2.rectangle(vis_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)

        vis_img = cv2.cvtColor(vis_img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(vis_img)

    def process(self, image: Image.Image, merge_lines: bool = True) -> Tuple[List[LineResult], float, Dict[str, float]]:
        """
        Processes an image:
        1. Detect line bounding boxes (RF-DETR)
        2. Optionally merge overlapping detections into complete lines
        3. Run HTR on lines
        """
        total_start = time.perf_counter()
        final_lines: List[LineResult] = []
        
        original_detection_count = 0
        merged_line_count = 0

        try:
            image_np = np.asarray(image.convert("RGB"))
            h, w = image_np.shape[:2]

            # DETECTION
            det_start = time.perf_counter()
            scale = min(1.0, 1152 / max(h, w))
            det_input = cv2.resize(image_np, (int(w * scale), int(h * scale)))
            det_tensor = torch.from_numpy(det_input).permute(2, 0, 1).float().div(255.0).to(self.device)

            detections = self.det_model.predict(det_tensor, threshold=self.conf_threshold)

            class_ids_raw = getattr(detections, "class_id", None)
            class_ids = np.asarray(class_ids_raw) if class_ids_raw is not None else np.array([])

            masks_raw = getattr(detections, "mask", None)
            masks = masks_raw

            confidence = getattr(detections, "confidence", None)
            conf_in_data = None
            if hasattr(detections, "data") and isinstance(getattr(detections, "data", None), dict):
                conf_in_data = detections.data.get("conf", None)

            if confidence is not None and len(confidence) > 0:
                scores = np.asarray(confidence)
            elif conf_in_data is not None and len(conf_in_data) > 0:
                scores = np.asarray(conf_in_data)
            else:
                if len(class_ids) > 0:
                    scores = np.ones(len(class_ids), dtype=np.float32)
                else:
                    scores = np.array([], dtype=np.float32)

            if masks is None or class_ids.size == 0:
                det_end = time.perf_counter()
                return [], 0.0, {
                    "total_time": det_end - total_start,
                    "det_time": det_end - det_start,
                    "rec_time": 0.0,
                    "lines_per_sec": 0.0,
                    "avg_conf": 0.0,
                }

            line_indices = np.where(class_ids >= CLASS_ID_UPRIGHT)[0]

            raw_lines = []
            for i in line_indices:
                m_resized = cv2.resize(masks[i].astype(np.uint8), (w, h))
                contours, _ = cv2.findContours(m_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    if len(cnt) >= 3:
                        x, y, bw, bh = cv2.boundingRect(cnt)
                        raw_lines.append({
                            "polygon": cnt.squeeze().tolist(),
                            "bbox": (x, y, x + bw, y + bh),
                            "conf": float(scores[i])
                        })

            original_detection_count = len(raw_lines)
            
            if not raw_lines:
                det_end = time.perf_counter()
                return [], 0.0, {
                    "total_time": det_end - total_start,
                    "det_time": det_end - det_start,
                    "rec_time": 0.0,
                    "lines_per_sec": 0.0,
                    "avg_conf": 0.0,
                }

            det_end = time.perf_counter()
            det_duration = det_end - det_start

            # MERGE OVERLAPPING LINES (conditional)
            if merge_lines and LINE_OVERLAP_THRESHOLD > 0:
                logger.info(f"Detected {original_detection_count} lines, merging overlapping...")
                
                merged_lines = merge_overlapping_lines(raw_lines, LINE_OVERLAP_THRESHOLD)
                merged_line_count = len(merged_lines)
                
                if merged_line_count < original_detection_count:
                    logger.info(f"Line merge: {original_detection_count} detections -> {merged_line_count} lines")
            else:
                logger.info(f"Detected {original_detection_count} lines, no merging (merge_lines={merge_lines})")
                merged_lines = raw_lines
                merged_line_count = original_detection_count

            sorted_indices = self.orderer.order([l["bbox"] for l in merged_lines])
            sorted_merged_lines = [merged_lines[i] for i in sorted_indices]

            # HTR RECOGNITION
            rec_start = time.perf_counter()

            with torch.inference_mode():
                for line_idx, line_data in enumerate(sorted_merged_lines):
                    cropped = _crop_line_region(
                        image_np,
                        line_data["bbox"],
                        line_data.get("polygon", [])
                    )
                    
                    try:
                        cropped_pil = Image.fromarray(cropped)
                    except Exception:
                        cropped_pil = Image.fromarray(np.full((64, 256, 3), 255, dtype=np.uint8))
                    
                    text, rec_confidence = self._recognize_single_line(cropped_pil)
                    
                    if rec_confidence < CONFIDENCE_RETRY_THRESHOLD:
                        best_text = text
                        best_conf = rec_confidence
                        
                        enhanced_images = _enhance_line_image_all_methods(cropped)
                        
                        if enhanced_images:
                            for method, enhanced_np in enhanced_images.items():
                                try:
                                    enhanced_pil = Image.fromarray(enhanced_np)
                                    alt_text, alt_conf = self._recognize_single_line(enhanced_pil)
                                    
                                    if alt_conf > best_conf:
                                        logger.debug(f"Line {line_idx + 1}: '{method}' improved: {best_conf:.3f} -> {alt_conf:.3f}")
                                        best_text = alt_text
                                        best_conf = alt_conf
                                        if alt_conf >= 0.7:
                                            break
                                except Exception:
                                    continue
                        
                        text = best_text
                        rec_confidence = best_conf
                    
                    final_lines.append(LineResult(
                        line_number=line_idx + 1,
                        text=text if text else "",
                        bbox=line_data["bbox"],
                        detection_confidence=line_data["conf"],
                        recognition_confidence=rec_confidence
                    ))

            rec_end = time.perf_counter()
            rec_duration = rec_end - rec_start

            total_end = time.perf_counter()
            avg_conf = float(np.mean([l.recognition_confidence for l in final_lines])) if final_lines else 0.0

            return final_lines, avg_conf, {
                "total_time": total_end - total_start,
                "det_time": det_duration,
                "rec_time": rec_duration,
                "lines_per_sec": len(final_lines) / rec_duration if rec_duration > 0 else 0,
                "avg_conf": avg_conf,
                "detections": original_detection_count,
                "merged_lines": merged_line_count,
                "merge_applied": merge_lines and merged_line_count < original_detection_count,
            }

        except Exception as e:
            raise HTRInferenceError(f"Inference failed: {e}")