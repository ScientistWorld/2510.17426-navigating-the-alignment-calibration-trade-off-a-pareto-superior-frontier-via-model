#!/bin/bash
# Evaluate saved method artifacts. This does not import from method/.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [ "$#" -eq 0 ]; then
  if [ -s checkpoints/qwen25_15b_mmlu_pro_12032_reproduce/manifest.json ]; then
    set -- checkpoints/qwen25_15b_mmlu_pro_12032_reproduce/manifest.json
  elif [ -s checkpoints/qwen25_15b_mmlu_pro_12032/manifest.json ] && \
       [ -s checkpoints/qwen25_15b_mmlu_pro_12032_extra_linear/manifest.json ]; then
    set -- \
      checkpoints/qwen25_15b_mmlu_pro_12032/manifest.json \
      checkpoints/qwen25_15b_mmlu_pro_12032_extra_linear/manifest.json
  else
    set -- checkpoints/qwen25_15b_mmlu_pro/manifest.json
  fi
fi

python eval/score_predictions.py --manifest "$@" --output scoring/scores.json
