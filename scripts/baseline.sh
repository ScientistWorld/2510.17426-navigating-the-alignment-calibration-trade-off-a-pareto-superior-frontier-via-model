#!/bin/bash
# Baselines: the two released parents, submitted unchanged.
#   checkpoints/qwen25_7b_pt/  pre-trained model   (lambda = 0)
#   checkpoints/qwen25_7b_it/  instruction-tuned   (lambda = 1)
# Each method directory just links the downloaded safetensors shards.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

link_model() {
  local src="$1" dst="$2"
  mkdir -p "$dst"
  rm -f "$dst"/*.safetensors
  for f in "$src"/*.safetensors; do
    ln -s "$(realpath --relative-to="$dst" "$f")" "$dst/$(basename "$f")"
  done
}

link_model "${BASE_MODEL_DIR:-data/downloads/models/Qwen2.5-7B}" checkpoints/qwen25_7b_pt
link_model "${INSTRUCT_MODEL_DIR:-data/downloads/models/Qwen2.5-7B-Instruct}" checkpoints/qwen25_7b_it
echo "Baseline method directories: checkpoints/qwen25_7b_pt checkpoints/qwen25_7b_it"
