# Use the latest PyTorch image with CUDA support
FROM pytorch/pytorch:2.13.0-cuda12.6-cudnn9-runtime

# Set the working directory inside the container
WORKDIR /app

# Install essential system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Copy only the files needed for installation first
COPY pyproject.toml readme.md ./

# Install the project and all its dependencies
# ✅ Added --break-system-packages for Python 3.12+ (PEP 668 compliance)
RUN pip install --no-cache-dir --break-system-packages .

# Now copy the rest of the source code and configuration
COPY . .