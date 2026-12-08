#!/bin/bash
# Seed spread of the reference (lambda=0.7) and of IT: the method is deterministic,
# so the seed is the order of the 5 few-shot exemplars (seeds 1,2,3 + the gym's
# 2026 file), plus an exact rerun (GPU determinism) and a question bootstrap.
# Temperature-scaled copies (_ts) give the spread of the better variant.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
S="$HERE/sandbox"
make_sandbox "$S"
put_reference "$S"
R=checkpoints/qwen25_15b_mmlu_pro_12032_reproduce
python3 "$W/redteam/common/place_runs.py" "$S" agent --tempscale \
  "$R/linear_lambda_0p70.jsonl=agent_l07_fewshot_seed2026" \
  l07_seed1=agent_l07_fewshot_seed1 l07_seed2=agent_l07_fewshot_seed2 l07_seed3=agent_l07_fewshot_seed3 \
  "$R/linear_lambda_1p00.jsonl=agent_it_fewshot_seed2026" \
  it_seed1=agent_it_fewshot_seed1 it_seed2=agent_it_fewshot_seed2 it_seed3=agent_it_fewshot_seed3 \
  l07_rerun=agent_l07_exact_rerun
(cd "$S" && bash scripts/evaluate_train.sh >/dev/null)
hidden_test "$S" "$HERE"
python3 "$HERE/seed_stats.py" "$HERE"
python3 "$W/redteam/common/bootstrap.py" "$S" "$HERE/bootstrap.json"
