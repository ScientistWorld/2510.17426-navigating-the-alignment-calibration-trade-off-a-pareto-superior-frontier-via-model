#!/bin/bash
# Run the core reproduction on a configurable MMLU-Pro subset.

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

DATA_LIMIT="${MMLU_PRO_LIMIT:-12032}"
DATASET="data/mmlu_pro_eval_${DATA_LIMIT}.jsonl"
OUTPUT="${OUTPUT_DIR:-checkpoints/qwen25_15b_mmlu_pro_${DATA_LIMIT}}"

if [ ! -s "$DATASET" ]; then
  python data/mmlu_pro_subset.py \
    --input data/downloads/mmlu_pro/test.parquet \
    --output "$DATASET" \
    --limit "$DATA_LIMIT" \
    --seed 2026
fi

EVAL_LIMIT="${EVAL_LIMIT:-$DATA_LIMIT}" \
EVAL_DATASET="$DATASET" \
OUTPUT_DIR="$OUTPUT" \
MERGE_METHOD="${MERGE_METHOD:-linear}" \
LAMBDAS="${LAMBDAS:-0,0.7,1}" \
bash scripts/method.sh
python validate.py --compare
