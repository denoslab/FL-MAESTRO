#!/usr/bin/env bash
# Sets up the 'ml' conda environment for FL-MAESTRO on a new machine.
# Requirements: conda installed, NVIDIA GPU with CUDA 12.x driver.
# Usage: bash setup_env.sh

set -e

ENV_NAME="ml"
PYTHON_VERSION="3.11"

echo "==> Creating conda environment '$ENV_NAME' with Python $PYTHON_VERSION..."
conda create -y -n "$ENV_NAME" python="$PYTHON_VERSION"

echo "==> Installing PyTorch 2.x with CUDA 12.4 wheels..."
conda run -n "$ENV_NAME" pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

echo "==> Installing project dependencies..."
conda run -n "$ENV_NAME" pip install \
    "numpy>=1.24" \
    "pydantic>=2.0" \
    "camel-ai==0.2.89" \
    "openai>=1.0" \
    "matplotlib>=3.7" \
    "scipy>=1.10" \
    "scikit-learn>=1.3" \
    "pyyaml>=6.0" \
    "tqdm>=4.65" \
    "pytest"

echo ""
echo "==> Done. Verify with:"
echo "    conda run -n $ENV_NAME python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\""
echo "    conda run -n $ENV_NAME python -m pytest tests/ -v"
