"""
Image Processing Utilities
==========================
Provides geometric image utilities for HTR.
Note: Image enhancement/preprocessing is handled by the external
image-enhance microservice (Single Source of Truth).
"""
import numpy as np
import cv2
import torch
from typing import Tuple, Optional, Dict, Any

from torchvision.transforms import v2 as transforms_v2
from torchvision.io import read_image, ImageReadMode


# =============================================================================
# IMAGE LOADING
# =============================================================================

def load_with_torchvision(img_path: str) -> np.ndarray:
    """
    Load image using torchvision and convert to numpy array.
    
    Args:
        img_path: Path to the image file
        
    Returns:
        Numpy array (H, W, C) in RGB format
    """
    img_tensor = read_image(str(img_path), mode=ImageReadMode.RGB)
    return img_tensor.permute(1, 2, 0).numpy()


def preprocess_resize_torch_transform(image, max_size: int = 1024, normalize: bool = True):
    """
    Resize image using torchvision.transforms.v2 with antialiasing.
    
    Args:
        image: PIL Image or numpy array
        max_size: Maximum dimension for resize
        normalize: Whether to normalize to float32 [0, 1]
        
    Returns:
        Preprocessed tensor or image
    """
    if isinstance(image, np.ndarray):
        image = torch.from_numpy(image)
    
    # Convert HWC to CHW format if needed
    if image.ndim == 3 and image.shape[2] in [1, 3]:
        image = image.permute(2, 0, 1)
    
    _, h, w = image.shape if isinstance(image, torch.Tensor) else (None, *image.size[::-1])
    
    transform_list = []
    
    # Only resize if image exceeds max_size
    if h > max_size or w > max_size:
        transform_list.append(transforms_v2.Resize(size=None, max_size=max_size, antialias=True))
    
    if normalize:
        transform_list.append(transforms_v2.ToDtype(torch.float32, scale=True))
    
    if transform_list:
        return transforms_v2.Compose(transform_list)(image)
    
    return image


# =============================================================================
# POLYGON-BASED CROPPING (Geometric Operation)
# =============================================================================

def crop_line_with_polygon(image: np.ndarray, polygon: list) -> Optional[np.ndarray]:
    """
    Crop text line region using polygon mask.
    
    This is a geometric operation required to feed the recognition model
    with precise line regions. Unlike image enhancement, this is not
    preprocessing but rather extracting the detected region.
    
    Args:
        image: Full image as numpy array (H, W, C) or (H, W)
        polygon: List of [x, y] coordinate pairs defining the polygon
        
    Returns:
        Cropped image with polygon region, white background outside,
        or None if polygon is invalid
    """
    # Validate polygon has enough points
    if len(polygon) < 3:
        return None
    
    # Convert polygon to numpy array
    polygon_array = np.array([[int(pt[0]), int(pt[1])] for pt in polygon], dtype=np.int32)
    
    # Calculate bounding rectangle
    x, y, w, h = cv2.boundingRect(polygon_array)
    
    # Validate dimensions
    if w <= 0 or h <= 0:
        return None
    
    # Crop to bounding rectangle
    cropped = image[y:y + h, x:x + w]
    if cropped.size == 0:
        return None
    
    # Create mask from polygon (offset to cropped coordinates)
    mask = np.zeros([h, w], dtype=np.uint8)
    offset = polygon_array - np.array([[x, y]])
    
    # Draw filled polygon on mask
    cv2.drawContours(mask, [offset], -1, 255, -1, cv2.LINE_AA)
    
    # Apply mask while preserving white background outside polygon
    if len(cropped.shape) == 3:
        # Color image: create white background and blend
        masked = cv2.bitwise_and(cropped, cropped, mask=mask)
        white_bg = np.ones_like(cropped, np.uint8) * 255
        cv2.bitwise_not(white_bg, white_bg, mask=mask)
        result = white_bg + masked
    else:
        # Grayscale: directly apply mask
        masked = cv2.bitwise_and(cropped, cropped, mask=mask)
        white_bg = np.ones_like(cropped, np.uint8) * 255
        cv2.bitwise_not(white_bg, white_bg, mask=mask)
        result = white_bg + masked
    
    return result


# =============================================================================
# BACKWARD COMPATIBILITY (Deprecated)
# =============================================================================

def denoise_image(image: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """
    DEPRECATED: Use external image-enhance microservice instead.
    
    This function is kept for backward compatibility only.
    Image preprocessing should be handled by the image-enhance API.
    
    Args:
        image: Input image
        strength: Denoising strength (ignored - uses API)
        
    Returns:
        Original image (no local processing)
    """
    import logging
    logger = logging.getLogger("htr_core.processing")
    logger.warning("denoise_image() is deprecated. Use external image-enhance API.")
    return image