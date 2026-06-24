#!/bin/bash
# Run the paper's proposed method: PT/IT model interpolation, then prediction.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python method/merge_predict.py \
  --base-model "${BASE_MODEL_DIR:-data/downloads/models/Qwen2.5-1.5B}" \
  --instruct-model "${INSTRUCT_MODEL_DIR:-data/downloads/models/Qwen2.5-1.5B-Instruct}" \
  --dataset "${EVAL_DATASET:-data/mmlu_pro_eval.jsonl}" \
  --fewshot-dataset "${FEWSHOT_DATASET:-data/mmlu_pro_fewshot.jsonl}" \
  --n-shots "${N_SHOTS:-5}" \
  --output-dir "${OUTPUT_DIR:-checkpoints/qwen25_15b_mmlu_pro}" \
  --merge-method "${MERGE_METHOD:-linear}" \
  --lambdas "${LAMBDAS:-0,0.7,1}" \
  --limit "${EVAL_LIMIT:-80}"

bash scripts/evaluate.sh "${OUTPUT_DIR:-checkpoints/qwen25_15b_mmlu_pro}/manifest.json"
