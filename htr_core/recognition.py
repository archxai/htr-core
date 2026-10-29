# htr_core/recognition.py
"""
Text recognition module for HTR using TrOCR.
Supports both PyTorch and ONNX models with automatic detection.
"""
import os
import logging
from threading import Lock
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import snapshot_download
from transformers import TrOCRProcessor, VisionEncoderDecoderConfig, VisionEncoderDecoderModel
from transformers.models.vit.modeling_vit import ViTEmbeddings, ViTPatchEmbeddings

from .config import ONNX_THREADS, HTR_BATCH_SIZE

logger = logging.getLogger("htr_core.recognition")

IMG_HEIGHT, IMG_WIDTH = 192, 1024
_PATCH_APPLIED, _PATCH_LOCK = False, Lock()

# Enable ONNX external data loading before any ONNX operations
os.environ['ONNXRUNTIME_ALLOW_EXTERNAL_DATA'] = '1'


def _patch_vit_embeddings() -> None:
    """
    Apply ViT embedding patches for custom image size support.
    Required for Estonian/Latvian models with non-standard sizes.
    """
    global _PATCH_APPLIED
    with _PATCH_LOCK:
        if _PATCH_APPLIED:
            return
        
        try:
            original_patch_forward = ViTPatchEmbeddings.forward
            original_embeddings_forward = ViTEmbeddings.forward
            
            def universal_patch_forward(self, pixel_values):
                return self.projection(pixel_values).flatten(2).transpose(1, 2)
            
            def universal_embeddings_forward(self, *args, **kwargs):
                kwargs['interpolate_pos_encoding'] = True
                return original_embeddings_forward(self, *args, **kwargs)
            
            ViTPatchEmbeddings.forward = universal_patch_forward
            ViTEmbeddings.forward = universal_embeddings_forward
            _PATCH_APPLIED = True
            logger.info("✓ ViT embedding patches applied")
        except Exception as e:
            logger.warning(f"Could not apply ViT patches: {e}")


# =============================================================================
# ONNX Recognition (from Multicentury-HTR-Demo)
# =============================================================================
def _onnx_generate_with_confidence(
    decoder,
    encoder_outputs: np.ndarray,
    batch_size: int,
    config: VisionEncoderDecoderConfig,
    max_length: int = 128
) -> Tuple[np.ndarray, float]:
    """
    Autoregressive decoding with per-sequence early stopping.
    Returns both generated token IDs and confidence score.
    
    Args:
        decoder: ONNX decoder session
        encoder_hidden_states: Encoder output
        batch_size: Number of images
        config: Model config
        max_length: Max tokens to generate
    
    Returns:
        Tuple of (generated token IDs, confidence score)
    """
    decoder_input_ids = np.full((batch_size, 1), config.decoder_start_token_id, dtype=np.int64)
    finished = np.zeros(batch_size, dtype=bool)
    token_probs = []
    
    for _ in range(max_length):
        decoder_outputs = decoder.run(None, {
            "input_ids": decoder_input_ids,
            "encoder_hidden_states": encoder_outputs
        })[0]
        
        next_token_logits = decoder_outputs[:, -1, :]
        
        # Apply softmax to get probabilities
        exp_logits = np.exp(next_token_logits - np.max(next_token_logits, axis=-1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        
        next_tokens = np.argmax(next_token_logits, axis=-1)
        token_prob = float(probs[0, next_tokens[0]])
        
        just_finished = (next_tokens == config.eos_token_id)
        finished = finished | just_finished
        next_tokens[finished] = config.pad_token_id
        
        # Only record probability if not finished and not a pad token
        if not finished[0] and next_tokens[0] != config.pad_token_id:
            token_probs.append(token_prob)
        
        next_tokens = next_tokens.reshape(-1, 1)
        decoder_input_ids = np.concatenate([decoder_input_ids, next_tokens], axis=1)
        
        if np.all(finished):
            break
    
    generated_ids = decoder_input_ids
    confidence = float(np.mean(token_probs)) if token_probs else 0.0
    
    return generated_ids, confidence


def _onnx_predict_text(
    image: Image.Image,
    processor: TrOCRProcessor,
    encoder,
    decoder,
    config: VisionEncoderDecoderConfig
) -> Tuple[str, float]:
    """
    Predict text from a line image using ONNX models.
    Returns both text and confidence score.
    """
    pixel_values = processor([image], return_tensors="pt").pixel_values.numpy()
    batch_size = pixel_values.shape[0]
    
    encoder_outputs = encoder.run(None, {"pixel_values": pixel_values})[0]
    generated_ids, confidence = _onnx_generate_with_confidence(
        decoder, encoder_outputs, batch_size, config
    )
    
    texts = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )
    
    text = texts[0] if texts else ""
    stripped_text = text.strip() if text else ""
    
    # If no text, return 0 confidence
    if not stripped_text:
        return "", 0.0
    
    return stripped_text, confidence


def _create_onnx_session_options() -> 'onnxruntime.SessionOptions':
    """
    Create ONNX Runtime session options with proper configuration
    for loading models with external data files.
    """
    import onnxruntime
    
    sess_options = onnxruntime.SessionOptions()
    sess_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    # Use configured thread count for better CPU utilization
    sess_options.intra_op_num_threads = ONNX_THREADS
    sess_options.inter_op_num_threads = min(4, max(1, ONNX_THREADS // 2))
    
    # Enable parallel execution for operators that support it
    sess_options.execution_mode = onnxruntime.ExecutionMode.ORT_PARALLEL
    
    # Allow external data paths (HuggingFace stores large models as separate files)
    try:
        sess_options.add_session_config_entry(
            "session.load_model_format.allow_external_data_for_initializers",
            "true"
        )
    except Exception as e:
        logger.warning(f"Could not set external data config: {e}")
    
    return sess_options


def _load_onnx_model(model_path: str, providers: List[str]) -> 'onnxruntime.InferenceSession':
    """
    Load an ONNX model with proper handling of external data files.
    
    HuggingFace stores large ONNX models with data in separate .onnx.data files.
    ONNX Runtime needs to be configured to allow these external files.
    """
    import onnxruntime
    
    # Create session options with external data support
    sess_options = _create_onnx_session_options()
    
    # First attempt: standard load
    try:
        return onnxruntime.InferenceSession(model_path, sess_options=sess_options, providers=providers)
    except Exception as e:
        logger.warning(f"Standard ONNX load failed: {e}")
    
    # Second attempt: try with different providers order
    try:
        alt_providers = providers[::-1] if len(providers) > 1 else providers
        return onnxruntime.InferenceSession(model_path, sess_options=sess_options, providers=alt_providers)
    except Exception as e:
        logger.warning(f"Alternative provider order failed: {e}")
    
    # Third attempt: disable optimization
    try:
        fallback_options = onnxruntime.SessionOptions()
        fallback_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        return onnxruntime.InferenceSession(model_path, sess_options=fallback_options, providers=providers)
    except Exception as e:
        logger.error(f"All ONNX loading attempts failed: {e}")
        raise RuntimeError(f"Failed to load ONNX model: {model_path}") from e


class TextRecognitionONNX:
    """ONNX-based text recognition for CUDA/CPU acceleration."""
    
    def __init__(
        self,
        model_path: str,
        device: str = 'cpu',
        batch_size: int = 10
    ):
        self.model_path = model_path
        self.device = device
        self.batch_size = batch_size
        self.processor = None
        self.encoder = None
        self.decoder = None
        self.config = None
        
        self._load_model()
    
    def _load_model(self) -> None:
        """Load ONNX encoder, decoder, processor, and config."""
        logger.info(f"Loading ONNX recognition model from {self.model_path}...")
        
        # Download if needed
        try:
            local_path = snapshot_download(repo_id=self.model_path)
        except Exception:
            local_path = self.model_path
        
        logger.info(f"Model downloaded/extracted to: {local_path}")
        
        # Determine providers
        providers = ['CPUExecutionProvider']
        if self.device == 'cuda' and torch.cuda.is_available():
            try:
                import onnxruntime
                if 'CUDAExecutionProvider' in onnxruntime.get_available_providers():
                    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            except ImportError:
                pass
        
        # Load processor with custom size
        self.processor = TrOCRProcessor.from_pretrained(
            local_path,
            use_fast=True,
            do_resize=True,
            size={'height': IMG_HEIGHT, 'width': IMG_WIDTH}
        )
        print(f"✓ ONNX Processor loaded: {IMG_HEIGHT}x{IMG_WIDTH}")
        
        # Load config for token IDs
        self.config = VisionEncoderDecoderConfig.from_pretrained(local_path)
        
        # Load ONNX models
        encoder_path = os.path.join(local_path, "encoder_model.onnx")
        decoder_path = os.path.join(local_path, "decoder_model.onnx")
        
        if not os.path.exists(encoder_path):
            raise FileNotFoundError(f"Encoder model not found: {encoder_path}")
        if not os.path.exists(decoder_path):
            raise FileNotFoundError(f"Decoder model not found: {decoder_path}")
        
        print(f"Loading ONNX encoder from {encoder_path}...")
        logger.info(f"Encoder path: {encoder_path}")
        
        # Check for external data files
        encoder_data_path = encoder_path + ".data"
        decoder_data_path = decoder_path + ".data"
        
        if os.path.exists(encoder_data_path):
            logger.info(f"Found external encoder data: {encoder_data_path}")
        if os.path.exists(decoder_data_path):
            logger.info(f"Found external decoder data: {decoder_data_path}")
        
        # Load with external data support
        self.encoder = _load_onnx_model(encoder_path, providers)
        print(f"✓ ONNX encoder loaded")
        
        print(f"Loading ONNX decoder from {decoder_path}...")
        logger.info(f"Decoder path: {decoder_path}")
        
        self.decoder = _load_onnx_model(decoder_path, providers)
        print(f"✓ ONNX decoder loaded")
        
        print(f"✓ ONNX models loaded | Providers: {providers} | Threads: {ONNX_THREADS}")
        logger.info(f"✓ ONNX recognition model loaded: {self.model_path}")
    
    def recognize_single_line(self, image: Image.Image) -> Tuple[str, float]:
        """Recognize text from a single line image using ONNX with real confidence."""
        try:
            text, confidence = _onnx_predict_text(
                image,
                self.processor,
                self.encoder,
                self.decoder,
                self.config
            )
            return text, confidence
            
        except Exception as e:
            logger.error(f"ONNX recognition failed: {e}")
            return "", 0.0
    
    def recognize_batch(self, images: List[Image.Image]) -> List[Tuple[str, float]]:
        """
        Recognize multiple line images in batch.
        
        For ONNX, this processes images sequentially but benefits from
        the increased thread count configured for the session.
        """
        if not images:
            return []
        
        results = []
        for img in images:
            text, conf = self.recognize_single_line(img)
            results.append((text, conf))
        
        return results
    
    def get_model_metadata(self) -> Dict[str, Any]:
        """Get model metadata."""
        return {
            "model_id": self.model_path,
            "architecture": "VisionEncoderDecoder (ONNX)",
            "format": "ONNX",
            "version_string": f"{self.model_path}@onnx",
            "thread_config": {
                "intra_op": ONNX_THREADS,
                "inter_op": min(4, max(1, ONNX_THREADS // 2))
            }
        }


# =============================================================================
# PyTorch Recognition (original implementation)
# =============================================================================
class TextRecognitionPyTorch:
    """PyTorch-based text recognition using TrOCR."""
    
    def __init__(
        self,
        model_path: str,
        device: str = 'cpu',
        batch_size: int = 1
    ):
        self.model_path = model_path
        self.device = device
        self.batch_size = batch_size
        self.processor = None
        self.model = None
        
        _patch_vit_embeddings()
        self._load_model()
    
    def _load_model(self) -> None:
        """Load TrOCR processor and model."""
        logger.info(f"Loading PyTorch recognition model from {self.model_path}...")
        
        try:
            local_path = snapshot_download(repo_id=self.model_path)
        except Exception:
            local_path = self.model_path
        
        self.processor = TrOCRProcessor.from_pretrained(
            local_path,
            do_resize=True,
            size={'height': IMG_HEIGHT, 'width': IMG_WIDTH}
        )
        print(f"✓ PyTorch Processor loaded: {IMG_HEIGHT}x{IMG_WIDTH}")
        
        self.model = VisionEncoderDecoderModel.from_pretrained(local_path).to(self.device)
        self.model.eval()
        logger.info(f"✓ PyTorch recognition model loaded: {self.model_path}")
    
    def recognize_single_line(self, image: Image.Image) -> Tuple[str, float]:
        """Recognize text from a single line image with confidence."""
        inputs = self.processor([image], return_tensors="pt").pixel_values.to(self.device)
        
        outputs = self.model.generate(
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
        
        # Calculate confidence from token probabilities
        eos_token_id = self.model.config.eos_token_id
        token_probs = []
        
        for t in range(min(len(scores_tuple), len(generated_ids) - 1)):
            token_id = generated_ids[t + 1]
            if token_id == eos_token_id:
                break
            logits = scores_tuple[t][0]
            prob = F.softmax(logits, dim=-1)[token_id].item()
            token_probs.append(prob)
        
        confidence = float(np.mean(token_probs)) if token_probs else 0.0
        return stripped_text, confidence
    
    def recognize_batch(self, images: List[Image.Image]) -> List[Tuple[str, float]]:
        """
        Recognize multiple line images in a single batch for better CPU utilization.
        
        PyTorch can process multiple images in parallel through batch matrix operations,
        which is more efficient than sequential processing.
        """
        if not images:
            return []
        
        results = []
        batch_size = min(HTR_BATCH_SIZE, len(images))
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            
            # Prepare batch inputs
            pixel_values = self.processor(batch, return_tensors="pt").pixel_values.to(self.device)
            
            # Generate with scores for confidence calculation
            outputs = self.model.generate(
                pixel_values,
                max_new_tokens=128,
                use_cache=True,
                return_dict_in_generate=True,
                output_scores=True
            )
            
            # Decode batch
            texts = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)
            
            # Calculate confidence for each image in batch
            for j, (generated_ids, text) in enumerate(zip(outputs.sequences, texts)):
                stripped_text = text.strip()
                if not stripped_text:
                    results.append(("", 0.0))
                    continue
                
                # Calculate confidence from token probabilities
                eos_token_id = self.model.config.eos_token_id
                token_probs = []
                
                for t in range(min(len(outputs.scores), len(generated_ids) - 1)):
                    token_id = generated_ids[t + 1]
                    if token_id == eos_token_id:
                        break
                    logits = outputs.scores[t][j]
                    prob = F.softmax(logits, dim=-1)[token_id].item()
                    token_probs.append(prob)
                
                confidence = float(np.mean(token_probs)) if token_probs else 0.0
                results.append((stripped_text, confidence))
        
        return results
    
    def get_model_metadata(self) -> Dict[str, Any]:
        """Get model metadata for versioning."""
        config = self.model.config
        return {
            "model_id": getattr(config, "_name_or_path", "unknown"),
            "architecture": getattr(config, "architectures", ["unknown"])[0],
            "transformers_version": getattr(config, "transformers_version", "unknown"),
            "format": "PyTorch",
            "version_string": f"{getattr(config, '_name_or_path', 'unknown')}@{getattr(config, 'transformers_version', 'unknown')}",
            "batch_support": True
        }


# =============================================================================
# Unified TextRecognition (auto-detects PyTorch vs ONNX)
# =============================================================================
class TextRecognition:
    """
    Unified text recognition with automatic PyTorch/ONNX detection.
    
    Automatically selects the appropriate backend based on:
    - Language configuration (is_onnx_model check)
    - Available hardware (CUDA for ONNX)
    """
    
    def __init__(
        self,
        model_path: str,
        device: str = 'cpu',
        batch_size: int = 1,
        force_backend: Optional[str] = None  # 'pytorch' or 'onnx' to force selection
    ):
        self.model_path = model_path
        self.device = device
        self.batch_size = batch_size
        self.backend = None
        self._recognizer = None
        
        self._select_backend(force_backend)
        self._load_model()
    
    def _select_backend(self, force_backend: Optional[str] = None) -> None:
        """Select PyTorch or ONNX backend based on model/config."""
        if force_backend:
            self.backend = force_backend.lower()
            logger.info(f"Forcing backend: {self.backend}")
            return
        
        # Check config for ONNX flag
        try:
            from .config import is_onnx_model, get_repo_for_language
            
            # Try to determine from repo name (quick check)
            if "-onnx" in self.model_path.lower() or "onnx" in self.model_path.lower():
                self.backend = "onnx"
                logger.info(f"Auto-detected ONNX model from path: {self.model_path}")
                return
            
            # Check config file for language
            for lang_key in ["finnish", "swedish", "estonian", "latvian"]:
                if get_repo_for_language(lang_key) == self.model_path:
                    if is_onnx_model(lang_key):
                        self.backend = "onnx"
                        logger.info(f"Auto-detected ONNX model for {lang_key}")
                    else:
                        self.backend = "pytorch"
                        logger.info(f"Auto-detected PyTorch model for {lang_key}")
                    return
            
        except ImportError:
            pass
        
        # Default to PyTorch
        self.backend = "pytorch"
        logger.info(f"Using default PyTorch backend")
    
    def _load_model(self) -> None:
        """Load the selected recognition model."""
        if self.backend == "onnx":
            self._recognizer = TextRecognitionONNX(
                model_path=self.model_path,
                device=self.device,
                batch_size=self.batch_size
            )
        else:
            self._recognizer = TextRecognitionPyTorch(
                model_path=self.model_path,
                device=self.device,
                batch_size=self.batch_size
            )
        
        logger.info(f"✓ TextRecognition initialized | Backend: {self.backend} | Device: {self.device}")
    
    def recognize_single_line(self, image: Image.Image) -> Tuple[str, float]:
        """Recognize text from a single line image."""
        return self._recognizer.recognize_single_line(image)
    
    def recognize_batch(
        self,
        images: List[Image.Image]
    ) -> List[Tuple[str, float]]:
        """
        Recognize text from a batch of line images.
        
        Uses native batch processing for better CPU/GPU utilization.
        For ONNX: processes sequentially with multi-threading
        For PyTorch: processes in parallel batches
        """
        return self._recognizer.recognize_batch(images)
    
    def get_model_metadata(self) -> Dict[str, Any]:
        """Get model metadata for versioning."""
        base_meta = self._recognizer.get_model_metadata()
        base_meta["backend"] = self.backend
        return base_meta


# Alias for backward compatibility
TextRecognitionPyTorchBackend = TextRecognitionPyTorch
TextRecognitionONNXBackend = TextRecognitionONNX