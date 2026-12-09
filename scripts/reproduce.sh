#!/bin/bash
# End-to-end reproduction of the gym's reference rows (needs 1 GPU, ~1 h):
#   baselines PT and IT, the paper's SLERP sweep with lambda* chosen on the
#   train slice, then train and hidden-test scoring of every method on disk.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

for path in data/downloads/models/Qwen2.5-7B/model.safetensors.index.json \
            data/downloads/models/Qwen2.5-7B-Instruct/model.safetensors.index.json; do
  [ -s "$path" ] || { echo "Missing $path. Run scripts/download.sh first." >&2; exit 1; }
done

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py --compare || true
