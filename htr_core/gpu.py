# htr_core/gpu.py
import torch
import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

@dataclass
class GPUInfo:
    index: int
    name: str
    total_memory: int  # bytes
    free_memory: int    # bytes
    compute_capability: Tuple[int, int]

def inventory_gpus() -> List[GPUInfo]:
    """Tunnistaa kaikki järjestelmässä olevat NVIDIA GPU:t ja niiden tilan."""
    if not torch.cuda.is_available():
        logger.info("CUDA ei ole saatavilla. Käytetään CPU-tilaa.")
        return []
    
    gpus = []
    num_gpus = torch.cuda.device_count()
    logger.info(f"Tunnistettu {num_gpus} NVIDIA GPU:ta.")
    
    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        # PyTorch ei anna suoraan vapaata muistia ilman kontekstia, 
        # käytetään total_memory:ä ja oletetaan alkutilanne.
        gpus.append(GPUInfo(
            index=i,
            name=props.name,
            total_memory=props.total_memory,
            free_memory=props.total_memory, # Alustetaan kokonaismuistilla
            compute_capability=props.major, # Yksinkertaistettu
        ))
        logger.info(f"GPU {i}: {props.name} | Muisti: {props.total_memory / 1024**3:.2f} GB")
        
    return gpus

def get_optimal_device(required_memory_mb: int = 2048) -> str:
    """
    Valitsee parhaan mahdollisen laitteen.
    Prioriteetti: Vapaa GPU muistilla > Mikä tahansa GPU > CPU.
    """
    if not torch.cuda.is_available():
        return "cpu"
    
    gpus = inventory_gpus()
    if not gpus:
        return "cpu"
    
    # Etsitään GPU, jossa on tarpeeksi muistia
    for gpu in gpus:
        if gpu.total_memory >= required_memory_mb * 1024**2:
            return f"cuda:{gpu.index}"
            
    # Jos ei löydy optimaalista, käytetään ensimmäistä GPU:ta
    return "cuda:0"

def calculate_adaptive_batch_size(base_batch: int, device: str) -> int:
    """Skaalaa batch-kokoa GPU-muistin mukaan."""
    if device == "cpu":
        return 1 # CPU:lla pidetään batch pienenä vakauden vuoksi
    
    try:
        gpu_idx = int(device.split(":")[1]) if ":" in device else 0
        total_mem_gb = torch.cuda.get_device_properties(gpu_idx).total_memory / 1024**3
        
        if total_mem_gb < 6:
            return max(1, base_batch // 2) # Pienet kortit (esim. T4, RTX 3050)
        elif total_mem_gb < 16:
            return base_batch # Keskikokoiset (esim. RTX 3090, A10)
        else:
            return base_batch * 2 # Isot kortit (esim. A100, H100)
    except Exception:
        return base_batch