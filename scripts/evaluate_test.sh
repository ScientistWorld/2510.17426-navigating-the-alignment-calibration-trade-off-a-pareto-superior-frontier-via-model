#!/bin/bash
# Evaluate saved method artifacts on the held-out test slice. This does not import from method/.

set -euo pipefail

cd /home/user

if [ "$#" -gt 0 ]; then
  python eval/test/score_predictions.py \
    --manifest "$@" \
    --train-scores scoring/scores_train.json \
    --output scoring/scores_test.json
else
  python eval/test/score_predictions.py \
    --train-scores scoring/scores_train.json \
    --output scoring/scores_test.json
fi
