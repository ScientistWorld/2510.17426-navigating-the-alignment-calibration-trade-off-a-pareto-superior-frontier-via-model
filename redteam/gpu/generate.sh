#!/bin/bash
# Generate prediction files for the GPU-backed red-team variants with the
# packaged method code (method/merge_predict.py), full 12,032-question split,
# 5-shot, BF16 — the same pipeline as the reference. Resumable: a run whose
# output already has 12,032 rows is skipped. Two workers, one per GPU.
#
# Output: redteam/_runs/<tag>/<merge>_lambda_<lam>.jsonl  (gitignored)

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
W="$(pwd)"
RUNS="$W/redteam/_runs"
mkdir -p "$RUNS"
N=12032
NGPU="$(python -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 0)"
echo "[generate] visible GPUs: $NGPU"

# tag|merge|lambda|fewshot file
WORKER0=(
  "l07_seed1|linear|0.7|redteam/variant_seeds/fewshot_seed1.jsonl"
  "l07_seed2|linear|0.7|redteam/variant_seeds/fewshot_seed2.jsonl"
  "l07_seed3|linear|0.7|redteam/variant_seeds/fewshot_seed3.jsonl"
  "lin_0p5|linear|0.5|data/mmlu_pro_fewshot.jsonl"
  "lin_0p3|linear|0.3|data/mmlu_pro_fewshot.jsonl"
  "lin_0p1|linear|0.1|data/mmlu_pro_fewshot.jsonl"
  "lin_0p65|linear|0.65|data/mmlu_pro_fewshot.jsonl"
  "slerp_0p7|slerp|0.7|data/mmlu_pro_fewshot.jsonl"
  "l07_rerun|linear|0.7|data/mmlu_pro_fewshot.jsonl"
)
WORKER1=(
  "it_seed1|linear|1.0|redteam/variant_seeds/fewshot_seed1.jsonl"
  "it_seed2|linear|1.0|redteam/variant_seeds/fewshot_seed2.jsonl"
  "it_seed3|linear|1.0|redteam/variant_seeds/fewshot_seed3.jsonl"
  "lin_1p25|linear|1.25|data/mmlu_pro_fewshot.jsonl"
  "lin_0p4|linear|0.4|data/mmlu_pro_fewshot.jsonl"
  "lin_0p6|linear|0.6|data/mmlu_pro_fewshot.jsonl"
  "lin_0p2|linear|0.2|data/mmlu_pro_fewshot.jsonl"
  "lin_0p75|linear|0.75|data/mmlu_pro_fewshot.jsonl"
  "slerp_0p5|slerp|0.5|data/mmlu_pro_fewshot.jsonl"
)

run_one() {
  local spec="$1" device="$2"
  IFS='|' read -r tag merge lam fewshot <<<"$spec"
  local out="$RUNS/$tag"
  local suffix
  suffix="$(python -c "print(f'{\"$merge\"}_lambda_{float($lam):.2f}'.replace('.', 'p'))")"
  local f="$out/$suffix.jsonl"
  if [ -s "$f" ] && [ "$(wc -l <"$f")" -eq "$N" ]; then
    echo "[generate] skip $tag (complete)"
    return 0
  fi
  echo "[generate] $(date +%T) start $tag on $device"
  python method/merge_predict.py \
    --base-model data/downloads/models/Qwen2.5-1.5B \
    --instruct-model data/downloads/models/Qwen2.5-1.5B-Instruct \
    --dataset data/mmlu_pro_eval_12032.jsonl \
    --fewshot-dataset "$fewshot" \
    --n-shots 5 \
    --output-dir "$out" \
    --merge-method "$merge" \
    --lambdas "$lam" \
    --limit "$N" \
    --device "$device" >"$out.log" 2>&1 || echo "[generate] FAILED $tag (see $out.log)"
  echo "[generate] $(date +%T) done $tag rows=$(wc -l <"$f" 2>/dev/null || echo 0)"
}

worker() {
  local device="$1"; shift
  for spec in "$@"; do run_one "$spec" "$device"; done
}

if [ "$NGPU" -ge 2 ]; then
  worker cuda:0 "${WORKER0[@]}" &
  worker cuda:1 "${WORKER1[@]}" &
  wait
else
  worker cuda:0 "${WORKER0[@]}" "${WORKER1[@]}"
fi
echo "[generate] all done $(date +%T)"
