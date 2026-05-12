import os
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.models.vit.modeling_vit import ViTEmbeddings, ViTPatchEmbeddings
from collections import defaultdict, deque
from pydantic import BaseModel, Field, ConfigDict
from rfdetr import RFDETRSeg2XLarge

# Attempt to import BetterTransformer
try:
    from optimum.bettertransformer import BetterTransformer
except ImportError:
    BetterTransformer = None

# --- CUSTOM EXCEPTIONS ---

class HTRCoreError(Exception):
    """Base exception for htr_core module."""
    pass

class HTRInferenceError(HTRCoreError):
    """Raised when AI model inference fails."""
    pass

# --- MODELS ---

class LineResult(BaseModel):
    """
    Represents the result of a single text line recognition.
    Uses Pydantic v2 for strict type validation and serialization.
    """
    model_config = ConfigDict(frozen=True)

    line_number: int = Field(..., description="The sequential number of the line")
    text: str = Field(..., description="The transcribed text content")
    bbox: Tuple[int, int, int, int] = Field(..., description="Bounding box in (x_min, y_min, x_max, y_max) format")
    detection_confidence: float = Field(..., description="Confidence score of the detection phase (0.0-1.0)")
    recognition_confidence: float = Field(..., description="Confidence score of the transcription phase (0.0-1.0)")

# --- CONSTANTS & GLOBALS ---

logger = logging.getLogger("htr_core")
DEFAULT_DETECTION_REPO_ID = "Kansallisarkisto/rfdetr-textline-textregion-detection-2xl"
DEFAULT_DETECTION_FILENAME = "checkpoint_best_total.pth"
IMG_HEIGHT = 192
IMG_WIDTH = 1024

LANGUAGE_MAP = {
    "estonian": "Kansallisarkisto/estonian-large-handwritten",
    "finnish": "Kansallisarkisto/multicentury-htr-model",
    "swedish": "Kansallisarkisto/multicentury-htr-model",
    "latvian": "Kansallisarkisto/latvian-large-handwritten",
}

_EMBEDDINGS_PATCHED = False
_PATCH_LOCK = threading.Lock()

def _patch_trocr_embeddings() -> None:
    """Monkey-patches ViT embeddings for variable input sizes via interpolation."""
    global _EMBEDDINGS_PATCHED
    with _PATCH_LOCK:
        if _EMBEDDINGS_PATCHED: return
        _EMBEDDINGS_PATCHED = True
        
        original_embeddings_forward = ViTEmbeddings.forward
        
        def patch_embeddings_forward(self: ViTPatchEmbeddings, *args: Any, **kwargs: Any) -> Any:
            pixel_values = args[0] if args else kwargs.get("pixel_values")
            return self.projection(pixel_values).flatten(2).transpose(1, 2)
        
        def patch_vit_forward(self: ViTEmbeddings, *args: Any, **kwargs: Any) -> Any:
            kwargs["interpolate_pos_encoding"] = True
            return original_embeddings_forward(self, *args, **kwargs)
            
        ViTPatchEmbeddings.forward = patch_embeddings_forward
        ViTEmbeddings.forward = patch_vit_forward

# --- UTILITIES ---

def _crop_line(image_np: np.ndarray, polygon: List[List[int]]) -> np.ndarray:
    """Crops a text line and fills background with white."""
    contour = np.array(polygon, dtype=np.int32)
    x, y, w, h = cv2.boundingRect(contour)
    if w <= 0 or h <= 0: 
        return np.full((64, 256, 3), 255, dtype=np.uint8)
    
    cropped = image_np[y:y+h, x:x+w]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [contour - [x, y]], -1, 255, -1, cv2.LINE_AA)
    
    return np.where(mask[:,:,None] == 255, cropped, 255)

class GraphBasedOrdering:
    """Determines reading order using DAG and topological sorting."""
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

# --- PROCESSOR ---

_MODEL_CACHE = {"det": None, "rec": {}}
_CACHE_LOCK = threading.Lock()

class HTRStandaloneProcessor:
    """Main processor for HTR. Handles detection, ordering, and transcription."""
    def __init__(
        self, 
        language: str, 
        device: Optional[str] = None, 
        mode: str = "Balanced",
        det_repo: str = DEFAULT_DETECTION_REPO_ID,
        det_file: str = DEFAULT_DETECTION_FILENAME
    ):
        lang_lower = language.lower()
        self.language_repo = LANGUAGE_MAP.get(lang_lower, language)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_threshold = 0.15 if mode == "Balanced" else 0.12
        self.det_repo = det_repo
        self.det_file = det_file
        self.orderer = GraphBasedOrdering()
        
        _patch_trocr_embeddings()
        
        if self.device == "cpu":            
            optimal_threads = min(32, os.cpu_count() or 1) 
            torch.set_num_threads(optimal_threads)
            torch.set_num_interop_threads(1)
            torch.set_float32_matmul_precision('high')
            self.batch_size = 1 
        else:
            self.batch_size = 16 
        
        self._load_models()

    def _load_models(self):
        with _CACHE_LOCK:
            if _MODEL_CACHE["det"] is None:
                logger.info(f"Loading Detection Model...")
                weights = hf_hub_download(repo_id=self.det_repo, filename=self.det_file)
                model = RFDETRSeg2XLarge(pretrain_weights=str(weights), device=self.device)
                model.optimize_for_inference()
                _MODEL_CACHE["det"] = model
            self.det_model = _MODEL_CACHE["det"]

            if self.language_repo not in _MODEL_CACHE["rec"]:
                logger.info(f"Loading Recognition Model ({self.language_repo})...")
                processor = TrOCRProcessor.from_pretrained(self.language_repo, size={"height": IMG_HEIGHT, "width": IMG_WIDTH})
                model = VisionEncoderDecoderModel.from_pretrained(self.language_repo, dtype=torch.float32).to(self.device)
                
                if BetterTransformer:
                    try:
                        model = BetterTransformer.transform(model)
                        logger.info("SUCCESS: BetterTransformer applied.")
                    except Exception as e:
                        logger.warning(f"BetterTransformer failed: {e}")

                model.eval()
                
                if self.device == "cpu":
                    try:
                        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                        logger.info("SUCCESS: Dynamic quantization applied.")
                    except Exception as e:
                        logger.warning(f"Quantization failed: {e}")
                
                _MODEL_CACHE["rec"][self.language_repo] = (model, processor)
            
            self.rec_model, self.processor = _MODEL_CACHE["rec"][self.language_repo]

    def process(self, image: Union[Image.Image, np.ndarray]) -> Tuple[List[LineResult], float]:
        """
        Executes the full HTR pipeline: Detection -> Ordering -> Recognition.
        
        Returns:
            A tuple containing:
            - List[LineResult]: The transcribed lines with metadata.
            - float: The overall average recognition confidence for the entire image.
        """
        total_start = time.perf_counter()
        
        try:
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            image_np = np.asarray(image.convert("RGB"))
            h, w = image_np.shape[:2]

            # --- 1. DETECTION PHASE ---
            det_start = time.perf_counter()
            logger.info(f"Starting detection on image {w}x{h}...")
            
            scale = min(1.0, 1152 / max(h, w))
            det_input = cv2.resize(image_np, (int(w * scale), int(h * scale)))
            det_tensor = torch.from_numpy(det_input).permute(2, 0, 1).float().div(255.0).to(self.device)
            
            detections = self.det_model.predict(det_tensor, threshold=self.conf_threshold)
            class_ids = np.asarray(getattr(detections, "class_id", []))
            masks = getattr(detections, "mask", None)
            scores = np.asarray(getattr(detections, "scores", []))
            
            if masks is None or class_ids.size == 0: 
                logger.info("No text lines detected.")
                return [], 0.0

            line_mask_indices = np.where(class_ids >= 2)[0]
            raw_lines = []
            for i in line_mask_indices:
                m_resized = cv2.resize(masks[i].astype(np.uint8), (w, h))
                contours, _ = cv2.findContours(m_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                det_conf = float(scores[i]) if scores.size > 0 else 0.0
                
                for cnt in contours:
                    if len(cnt) >= 3:
                        poly = cnt.squeeze().tolist()
                        x, y, lw, lh = cv2.boundingRect(cnt)
                        raw_lines.append({
                            "polygon": poly, 
                            "bbox": (x, y, x + lw, y + lh),
                            "detection_confidence": det_conf
                        })

            if not raw_lines: 
                logger.info("No valid text line contours found.")
                return [], 0.0

            ordered_indices = self.orderer.order([r["bbox"] for r in raw_lines])
            det_end = time.perf_counter()
            logger.info(f"Detection completed in {det_end - det_start:.3f}s. Found {len(ordered_indices)} lines.")

            # --- 2. RECOGNITION PHASE ---
            rec_start = time.perf_counter()
            final_results = []
            total_lines = len(ordered_indices)
            total_batches = (total_lines + self.batch_size - 1) // self.batch_size
            
            logger.info(f"Starting transcription: {total_lines} lines across {total_batches} batches (Batch Size: {self.batch_size})")
            
            with torch.inference_mode():
                for i in range(0, total_lines, self.batch_size):
                    batch_start = time.perf_counter()
                    batch_num = (i // self.batch_size) + 1
                    batch_idx_list = ordered_indices[i : i + self.batch_size]
                    batch_images = []
                    
                    for idx in batch_idx_list:
                        line_data = raw_lines[idx]
                        cropped = _crop_line(image_np, line_data["polygon"])
                        batch_images.append(Image.fromarray(cropped))
                    
                    inputs = self.processor(batch_images, return_tensors="pt", padding=True).pixel_values.to(self.device, torch.float32)
                    
                    outputs = self.rec_model.generate(
                        inputs, 
                        max_new_tokens=128, 
                        use_cache=True, 
                        return_dict_in_generate=True, 
                        output_scores=True
                    )
                    
                    generated_ids = outputs.sequences
                    scores_tuple = outputs.scores
                    texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
                    
                    # Calculate batch-level recognition confidence
                    batch_rec_confidences = []
                    current_batch_size = len(texts)
                    eos_token_id = self.rec_model.config.eos_token_id

                    for b in range(current_batch_size):
                        token_probs = []
                        max_steps = min(len(scores_tuple), generated_ids.shape[1] - 1)
                        
                        for t in range(max_steps):
                            token_id = generated_ids[b, t+1]
                            if token_id == eos_token_id:
                                break
                                
                            logits = scores_tuple[t][b]
                            prob = F.softmax(logits, dim=-1)[token_id].item()
                            token_probs.append(prob)
                        
                        avg_token_prob = float(np.mean(token_probs)) if token_probs else 0.0
                        batch_rec_confidences.append(avg_token_prob)

                    batch_avg_conf = float(np.mean(batch_rec_confidences)) if batch_rec_confidences else 0.0

                    for j, text in enumerate(texts):
                        global_line_num = i + j + 1
                        original_idx = batch_idx_list[j]
                        line_meta = raw_lines[original_idx]
                        
                        final_results.append(LineResult(
                            line_number=global_line_num, 
                            text=text.strip() or "[no text]", 
                            bbox=line_meta["bbox"],
                            detection_confidence=line_meta["detection_confidence"],
                            recognition_confidence=batch_rec_confidences[j]
                        ))
                    
                    batch_end = time.perf_counter()                
                    logger.info(f"  -> Batch {batch_num}/{total_batches} processed in {batch_end - batch_start:.3f}s (Avg Rec Conf: {batch_avg_conf:.3f})")

            rec_end = time.perf_counter()
            total_end = time.perf_counter()

            # --- FINAL PERFORMANCE REPORT ---
            total_duration = total_end - total_start
            det_duration = det_end - det_start
            rec_duration = rec_end - rec_start
            overall_rec_conf = np.mean([r.recognition_confidence for r in final_results]) if final_results else 0.0
            
            logger.info("="*50)
            logger.info(f"PERFORMANCE REPORT")
            logger.info(f"Total Time:        {total_duration:.3f}s")
            logger.info(f"  - Detection:     {det_duration:.3f}s ({ (det_duration/total_duration)*100:.1f}%)")
            logger.info(f"  - Recognition:   {rec_duration:.3f}s ({ (rec_duration/total_duration)*100:.1f}%)")
            logger.info(f"  - Avg Rec Conf:  {overall_rec_conf:.3f}")
            logger.info(f"Lines per second:  {len(final_results) / rec_duration:.2f} lines/s")
            logger.info("="*50)

            # CHANGED: Returning both results and the aggregate confidence score
            return final_results, float(overall_rec_conf)

        except Exception as e:
            logger.error(f"Inference pipeline failed: {e}")
            raise HTRInferenceError(f"Failed to process image: {str(e)}") from e