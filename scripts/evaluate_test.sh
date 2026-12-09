#!/bin/bash
# Hidden test: score every method directory under checkpoints/ on the held-out
# questions in eval/test/ and write scoring/scores_test.json. Takes no
# arguments. Needs one GPU. A stale scores file is removed first; a method
# that fails gets the worst value of every metric.
# This does not import from method/.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

rm -f scoring/scores_test.json
python eval/test/score_models.py --checkpoints checkpoints --output scoring/scores_test.json
