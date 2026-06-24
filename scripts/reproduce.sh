#!/bin/bash
# End-to-end reproduction once data/models are available. This regenerates the
# full Qwen2.5-1.5B linear frontier used by the current scoring target.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA_LIMIT="${MMLU_PRO_LIMIT:-12032}"
DATASET="data/mmlu_pro_eval_${DATA_LIMIT}.jsonl"
OUTPUT="${OUTPUT_DIR:-checkpoints/qwen25_15b_mmlu_pro_${DATA_LIMIT}_reproduce}"

python - <<'PY'
from pathlib import Path
for path in [
    Path("data/downloads/models/Qwen2.5-1.5B/model.safetensors"),
    Path("data/downloads/models/Qwen2.5-1.5B-Instruct/model.safetensors"),
    Path("data/downloads/mmlu_pro/test.parquet"),
    Path("data/downloads/mmlu_pro/validation.parquet"),
]:
    if not path.exists():
        raise SystemExit(f"Missing required artifact: {path}. Run scripts/download.sh first.")
PY

if [ ! -s "$DATASET" ]; then
  python data/mmlu_pro_subset.py \
    --input data/downloads/mmlu_pro/test.parquet \
    --output "$DATASET" \
    --limit "$DATA_LIMIT" \
    --seed 2026
fi

if [ ! -s data/mmlu_pro_fewshot.jsonl ]; then
  python data/mmlu_pro_subset.py \
    --input data/downloads/mmlu_pro/validation.parquet \
    --output data/mmlu_pro_fewshot.jsonl \
    --limit 70 \
    --seed 2026
fi

EVAL_LIMIT="${EVAL_LIMIT:-$DATA_LIMIT}" \
EVAL_DATASET="$DATASET" \
FEWSHOT_DATASET="${FEWSHOT_DATASET:-data/mmlu_pro_fewshot.jsonl}" \
N_SHOTS="${N_SHOTS:-5}" \
OUTPUT_DIR="$OUTPUT" \
MERGE_METHOD="${MERGE_METHOD:-linear}" \
LAMBDAS="${LAMBDAS:-0,0.7,0.8,0.9,1}" \
bash scripts/method.sh

bash scripts/evaluate_train.sh "$OUTPUT/manifest.json"
bash scripts/evaluate_test.sh "$OUTPUT/manifest.json"

python validate.py --compare
