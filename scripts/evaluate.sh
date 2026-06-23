#!/bin/bash
# Evaluate saved method artifacts. This does not import from method/.

set -euo pipefail

cd /home/user

MANIFEST="${1:-checkpoints/qwen25_15b_mmlu_pro/manifest.json}"
python eval/score_predictions.py --manifest "$MANIFEST" --output scoring/scores.json
