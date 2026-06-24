#!/bin/bash
# Evaluate saved method artifacts on the visible train slice. This does not import from method/.

set -euo pipefail

cd /home/user

if [ "$#" -gt 0 ]; then
  python eval/train/score_predictions.py --manifest "$@" --output scoring/scores_train.json
else
  python eval/train/score_predictions.py --output scoring/scores_train.json
fi
