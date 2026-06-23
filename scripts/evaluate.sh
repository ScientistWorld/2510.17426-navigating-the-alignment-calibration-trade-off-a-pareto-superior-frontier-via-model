#!/bin/bash
# Evaluate saved method artifacts. This does not import from method/.

set -euo pipefail

cd /home/user

if [ "$#" -eq 0 ]; then
  set -- checkpoints/qwen25_15b_mmlu_pro/manifest.json
fi

python eval/score_predictions.py --manifest "$@" --output scoring/scores.json
