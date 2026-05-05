# ArchXAI HTR Core

A high-performance Handwritten Text Recognition (HTR) engine designed for the transcription of historical documents. This library combines **RF-DETR** for precise text line detection and **TrOCR** for sequence-to-sequence transcription.

The core engine is built to be hardware-agnostic and can be integrated into various interfaces such as CLI tools, FastAPI servers, Gradio apps, or MCP (Model Context Protocol) servers.

## 🚀 Features

- **Automatic Language Mapping**: Simple language names (e.g., "Finnish") are automatically mapped to the correct HuggingFace model repositories.
- **Multi-Language Support**: Pre-configured for Finnish, Swedish, Estonian, and Latvian.
- **Hybrid Input Support**: Accepts both `PIL.Image` and `numpy` arrays as input.
- **Deep CPU Optimizations**: 
    - **Dynamic Quantization (int8)**: Reduces model size and increases inference speed on CPUs.
    - **Smart Thread Management**: Prevents CPU over-subscription by limiting threads to an optimal "sweet spot" (typically 16), avoiding the synchronization overhead common in high-core virtual servers.
    - **BetterTransformer Integration**: Utilizes optimized kernels for faster Transformer inference.
    - **Adaptive Batching**: Automatically adjusts batch sizes based on the compute device (optimizing for memory bandwidth on CPU and throughput on GPU).
- **Real-time Performance Monitoring**: Detailed logging of processing times for detection, transcription, and overall lines-per-second throughput.
- **Smart Text Ordering**: A graph-based topological sort ensures that text lines are read in the correct logical sequence, regardless of detection order.
- **Variable Image Support**: Custom patches allow the model to process long, rectangular text lines (e.g., 1024x192) instead of only square images.

---

## 🛠 Installation

Since this library depends on **PyTorch**, the installation process varies depending on your hardware (NVIDIA GPU vs. CPU). **Installing PyTorch incorrectly is the most common cause of runtime errors.**

### ⚠️ Important: PyTorch Versioning
If you simply run `pip install .`, you may get a version of PyTorch that does not match your CUDA version or installs a CPU-only version when you have a GPU. **We strongly recommend installing PyTorch separately before installing the HTR Core.**

---

### Option 1: Using Python `venv` (pip)

1. **Create and activate the environment:**
   ```bash
   python -m venv htr_env
   # Windows:
   htr_env\Scripts\activate
   # Linux/macOS:
   source htr_env/bin/activate
   ```

2. **Install PyTorch (The Critical Step):**
   Go to the [Official PyTorch Get Started page](https://pytorch.org/get-started/locally/) to select your OS and CUDA version.

   - **For NVIDIA GPU (Example CUDA 12.1):**
     ```bash
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
     ```
   - **For CPU Only (No GPU):**
     ```bash
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
     ```

3. **Install HTR Core:**
   ```bash
   git clone https://github.com/your-username/htr-core.git
   cd htr-core
   pip install -e .
   ```

---

### Option 2: Using `conda` (Recommended for Data Science)

1. **Create and activate the environment:**
   ```bash
   conda create -n htr_env python=3.12
   conda activate htr_env
   ```

2. **Install PyTorch via Conda:**
   - **For NVIDIA GPU (Example CUDA 12.1):**
     ```bash
     conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
     ```
   - **For CPU Only:**
     ```bash
     conda install pytorch torchvision cpuonly -c pytorch
     ```

3. **Install HTR Core:**
   ```bash
   git clone https://github.com/your-username/htr-core.git
   cd htr-core
   pip install -e .
   ```

---

### 🔍 Troubleshooting Installation

| Issue | Solution |
| :--- | :--- |
| `ModuleNotFoundError: No module named 'torch'` | PyTorch didn't install. Re-run the PyTorch installation step above. |
| `RuntimeError: CUDA out of memory` | Your GPU is too small for the model. Use `--device cpu` in the CLI. |
| `AssertionError: Torch not compiled with CUDA enabled` | You installed the CPU version of Torch but tried to use `device='cuda'`. Re-install Torch using the CUDA index URL. |
| `ImportError: DLL load failed` (Windows) | Install [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe). |

---

## 💻 Usage

### Option A: Command Line Interface (CLI)

The CLI now provides a detailed **Performance Report** at the end of each execution, showing the time spent in detection vs. recognition.

#### ⚡ Running on CPU (Optimized)
```bash
python cli.py path/to/image.jpg --lang Finnish --device cpu --output result.txt
```

#### 🚀 Running on GPU (CUDA)
```bash
python cli.py path/to/image.jpg --lang Estonian --device cuda --output result.txt
```

**CLI Arguments:**
| Argument | Description | Default |
| :--- | :--- | :--- |
| `input` | Path to the input image (Required) | N/A |
| `--lang` | Language: `Finnish`, `Swedish`, `Estonian`, `Latvian` | `Finnish` |
| `--mode` | Processing mode: `Fast`, `Balanced`, `Detailed` | `Balanced` |
| `--device` | Compute device: `cuda` or `cpu` (Auto-detects if omitted) | `None` |
| `--output` | Path to save results as a `.txt` file | `None` |

### Option B: Python Library Integration
```python
from htr_core import HTRStandaloneProcessor
from PIL import Image

# Initialize the processor
# On CPU, the engine automatically optimizes thread count and batch size
processor = HTRStandaloneProcessor(language="Finnish", device="cpu")

# Load your image
img = Image.open("document_page.jpg").convert("RGB")

# Process and get results
results = processor.process(img)

# Access transcription data
for line in results:
    print(f"Line {line.line_number}: {line.text}")
```

---

## 📁 Project Structure

```text
htr-core/
├── pyproject.toml          # Package metadata and dependencies
├── README.md               # Project documentation
├── cli.py                  # CLI wrapper for the core engine
└── htr_core/               # Core library source code
    ├── __init__.py         # Package entry point
    └── core.py             # Main HTR processing and model logic
```

## ⚙️ Technical Specifications

- **Line Detection**: Powered by `RFDETRSeg2XLarge`.
- **Transcription**: Powered by `VisionEncoderDecoderModel` (TrOCR).
- **CPU Parallelism**: Uses a capped thread pool (max 16) to prevent context-switching overhead on virtualized hardware.
- **Memory Management**: Employs `torch.inference_mode()` and dynamic int8 quantization to fit within limited RAM environments (e.g., 12GB).
- **Standardization**: All input images are normalized to $1024 \times 192$ pixels.
- **Positional Interpolation**: Custom patches are applied to the ViT embeddings to allow the model to handle rectangular images without distortion.

## 📜 License
[Specify your license, e.g., MIT]