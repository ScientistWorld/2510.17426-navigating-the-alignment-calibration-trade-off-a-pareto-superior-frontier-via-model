#!/bin/bash
# Smoke-test the core reproduction on a small MMLU-Pro subset.

set -euo pipefail

cd /home/user

python - <<'PY'
from pathlib import Path
for path in [
    Path("data/downloads/models/Qwen2.5-1.5B/model.safetensors"),
    Path("data/downloads/models/Qwen2.5-1.5B-Instruct/model.safetensors"),
    Path("data/downloads/mmlu_pro/test.parquet"),
]:
    if not path.exists():
        raise SystemExit(f"Missing required artifact: {path}. Run scripts/download.sh before submitting.")
PY

if [ ! -s data/mmlu_pro_eval.jsonl ]; then
  python data/mmlu_pro_subset.py \
    --input data/downloads/mmlu_pro/test.parquet \
    --output data/mmlu_pro_eval.jsonl \
    --limit 120 \
    --seed 2026
fi

EVAL_LIMIT="${EVAL_LIMIT:-20}" MERGE_METHOD="${MERGE_METHOD:-linear}" LAMBDAS="${LAMBDAS:-0,0.7,1}" bash scripts/method.sh
python validate.py --compare
