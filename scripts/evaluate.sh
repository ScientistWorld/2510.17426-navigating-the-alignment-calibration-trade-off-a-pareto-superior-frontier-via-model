#!/bin/bash
# Score every method on both slices; scoring/scores.json mirrors the held-out
# test-slice numbers (the reproduction's headline result).

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
