#!/bin/bash
# Score every method directory under checkpoints/ on the visible train slice
# (data/mmlu_pro_train.jsonl) and write scoring/scores_train.json.
# Needs one GPU. Extra arguments are passed to eval/train/score_models.py
# (e.g. --methods NAME ... to score a subset, --device cuda:1).
# This does not import from method/.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python eval/train/score_models.py --checkpoints checkpoints --output scoring/scores_train.json "$@"
