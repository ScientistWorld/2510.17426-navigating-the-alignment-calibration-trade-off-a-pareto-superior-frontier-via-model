#!/bin/bash
# Extend the core reproduction with the remaining visible paper-reported
# Qwen2.5-1.5B linear interpolation coefficients.

set -euo pipefail

cd /home/user

python - <<'PY'
from pathlib import Path
for path in [
    Path("data/downloads/models/Qwen2.5-1.5B/model.safetensors"),
    Path("data/downloads/models/Qwen2.5-1.5B-Instruct/model.safetensors"),
    Path("data/downloads/mmlu_pro/test.parquet"),
    Path("checkpoints/qwen25_15b_mmlu_pro_12032/manifest.json"),
]:
    if not path.exists():
        raise SystemExit(f"Missing required artifact: {path}. Run scripts/download.sh or the core reproduction first.")
PY

DATA_LIMIT="${MMLU_PRO_LIMIT:-12032}"
DATASET="data/mmlu_pro_eval_${DATA_LIMIT}.jsonl"
OUTPUT_EXTRA="${OUTPUT_DIR:-checkpoints/qwen25_15b_mmlu_pro_${DATA_LIMIT}_extra_linear}"

if [ ! -s "$DATASET" ]; then
  python data/mmlu_pro_subset.py \
    --input data/downloads/mmlu_pro/test.parquet \
    --output "$DATASET" \
    --limit "$DATA_LIMIT" \
    --seed 2026
fi

EVAL_LIMIT="${EVAL_LIMIT:-$DATA_LIMIT}" \
EVAL_DATASET="$DATASET" \
OUTPUT_DIR="$OUTPUT_EXTRA" \
MERGE_METHOD="${MERGE_METHOD:-linear}" \
LAMBDAS="${LAMBDAS:-0.8,0.9}" \
bash scripts/method.sh

bash scripts/evaluate.sh \
  checkpoints/qwen25_15b_mmlu_pro_12032/manifest.json \
  "$OUTPUT_EXTRA/manifest.json"

python validate.py --compare
