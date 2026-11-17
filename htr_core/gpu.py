# htr_core/gpu.py
import os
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

    Voidaan pakottaa ympäristömuuttujalla ARCHXAI_DEVICE:
      cpu | cuda | cuda:0 | rocm | directml
    """
    # --- Käyttäjän pakottama laite (korkein prioriteetti) ---
    forced = os.getenv("ARCHXAI_DEVICE", "").strip().lower()
    if forced:
        logger.info(f"Device pakotettu ympäristömuuttujalla ARCHXAI_DEVICE={forced}")
        # Normalisoi: 'rocm' -> 'cuda' (ROCm palauttaa CUDA API:n)
        if forced == "rocm":
            if torch.cuda.is_available():
                return "cuda:0"
            logger.warning("ARCHXAI_DEVICE=rocm mutta torch.cuda ei saatavilla; käytetään cpu")            
            return "cpu"
        if forced in ("directml", "dml"):
            return "directml"
        return forced  # cpu, cuda, cuda:0 jne.
    
    if not torch.cuda.is_available():
        logger.info("CUDA ei ole saatavilla. Käytetään CPU-tilaa.")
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


def to_torch_device(device: str) -> str:
    """
    Muuntaa loogisen device-merkkijonon torch-käyttöön kelpoiseksi.

    RF-DETR ja PyTorch-recognition siirtävät device:n suoraan torchille,
    mutta 'directml' ei ole kelvollinen torch-device. ROCm käyttää 'cuda'.
    Palauttaa 'cpu' jos mitään ei voida ratkaista.
    """
    device = (device or "cpu").strip().lower()
    if device in ("directml", "dml"):
        # DirectML:lle ei ole vakiintunutta torch-device-stringiä;
        # varmistetaan ettei koodi kaadu torchin puolella.
        return "cpu"
    if device == "rocm":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def calculate_adaptive_batch_size(base_batch: int, device: str) -> int:
    """Skaalaa batch-kokoa GPU-muistin mukaan."""
    if device == "cpu":
        return 1 # CPU:lla pidetään batch pienenä vakauden vuoksi
    if device in ("directml", "dml"):
        return max(1, base_batch // 2) # DirectML: pidetään kohtuullisena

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

