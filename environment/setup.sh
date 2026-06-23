#!/bin/bash
# Install Python packages into the container overlay.

set -euo pipefail

uv pip install --system \
  torch==2.7.1 \
  transformers==4.53.0 \
  accelerate==1.8.1 \
  safetensors==0.5.3 \
  datasets==3.6.0 \
  huggingface_hub==0.33.0 \
  numpy==2.2.6 \
  pandas==2.3.0 \
  pyarrow==20.0.0 \
  sentencepiece==0.2.0 \
  tqdm==4.67.1
