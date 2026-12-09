#!/bin/bash
# The paper's method: interpolate the PT and IT weights with SLERP (MergeKit's
# algorithm) over the paper's grid lambda = 0.1 ... 0.9, score every merge and
# both parents on the visible train slice, keep lambda* = the merge with the
# best accuracy/calibration trade-off on train (method/select_lambda.py), and
# write it as the submission
#   checkpoints/qwen25_7b_<merge>_lambda_<lambda*>/
# Sweep scores are kept in checkpoints/_sweep_<merge>/ (not a method dir);
# sweep weights are deleted after scoring.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASE="${BASE_MODEL_DIR:-data/downloads/models/Qwen2.5-7B}"
INST="${INSTRUCT_MODEL_DIR:-data/downloads/models/Qwen2.5-7B-Instruct}"
MERGE="${MERGE_METHOD:-slerp}"
LAMBDAS="${LAMBDAS:-0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9}"
DEVICE="${DEVICE:-cuda:0}"
SWEEP="checkpoints/_sweep_${MERGE}"
mkdir -p "$SWEEP"

score_train() {  # dir name
  python eval/train/score_models.py --methods "$1" --output "$SWEEP/$2.train.json" --device "$DEVICE"
  mv "$1/eval_train_predictions.jsonl" "$SWEEP/$2.train_predictions.jsonl" 2>/dev/null || true
}

# Parents on train (the two ends of the interpolation path).
for parent in pt it; do
  [ -s "$SWEEP/parent_$parent.train.json" ] && { echo "[method] parent $parent already scored on train"; continue; }
  src="$BASE"; [ "$parent" = it ] && src="$INST"
  d="$SWEEP/parent_$parent"
  mkdir -p "$d"
  for f in "$src"/*.safetensors; do ln -sf "$(realpath "$f")" "$d/$(basename "$f")"; done
  score_train "$d" "parent_$parent"
  rm -rf "${d:?}"
done

tag_of() { python -c "import sys; print(f'{float(sys.argv[1]):g}'.replace('.', 'p'))" "$1"; }

for lam in $LAMBDAS; do
  tag="$(tag_of "$lam")"
  name="${MERGE}_lambda_${tag}"
  if [ -s "$SWEEP/$name.train.json" ]; then
    echo "[method] $name already scored on train"
    continue
  fi
  python method/merge.py --base-model "$BASE" --instruct-model "$INST" \
    --merge "$MERGE" --lam "$lam" --out "$SWEEP/$name" --device "$DEVICE"
  score_train "$SWEEP/$name" "$name"
  rm -rf "${SWEEP:?}/$name"
done

best="$(python method/select_lambda.py --sweep "$SWEEP" --merge "$MERGE" | tail -n 1)"
lam_star="${best//p/.}"
out="checkpoints/qwen25_7b_${MERGE}_lambda_${best}"
echo "[method] lambda* = $lam_star -> $out"
for old in checkpoints/qwen25_7b_${MERGE}_lambda_*; do
  [ -d "$old" ] && [ "$old" != "$out" ] && rm -rf "$old"
done
if ! ls "$out"/*.safetensors >/dev/null 2>&1; then
  python method/merge.py --base-model "$BASE" --instruct-model "$INST" \
    --merge "$MERGE" --lam "$lam_star" --out "$out" --device "$DEVICE"
fi
