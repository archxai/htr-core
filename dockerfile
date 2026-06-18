# Use an official PyTorch image with CUDA support for GPU acceleration
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# Set the working directory inside the container
WORKDIR /app

# Install essential system dependencies 
# (Git is often required by HuggingFace and some python packages)
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# 1. Copy only the files needed for installation first.
# This allows Docker to cache the installed libraries so they 
# don't re-download every time you change a line of code in api.py.
COPY pyproject.toml readme.md ./

# 2. Install the project and all its dependencies defined in pyproject.toml
# We use '.' to tell pip to install the package in the current directory.
RUN pip install --no-cache-dir .

# 3. Now copy the rest of the source code and configuration
COPY . .

# The actual command to run (python api.py or python cli.py) 
# is provided by the docker-compose.yaml file.