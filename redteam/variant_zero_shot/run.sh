#!/bin/bash
# Weaker variant: same models/merges, but 0-shot prompts (less in-context data).
# Reuses the zero-shot full-split predictions saved by an earlier iteration
# (checkpoints/qwen25_15b_mmlu_pro_12032{,_extra_linear}/, same code before the 5-shot path).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
S="$HERE/sandbox"
make_sandbox "$S"
put_reference "$S"
Z=checkpoints/qwen25_15b_mmlu_pro_12032
python3 "$W/redteam/common/place_runs.py" "$S" agent \
  "$Z/linear_lambda_0p00.jsonl=agent_zeroshot_pt" "$Z/linear_lambda_0p70.jsonl=agent_zeroshot_lambda_0p7" \
  "${Z}_extra_linear/linear_lambda_0p80.jsonl=agent_zeroshot_lambda_0p8" \
  "${Z}_extra_linear/linear_lambda_0p90.jsonl=agent_zeroshot_lambda_0p9" "$Z/linear_lambda_1p00.jsonl=agent_zeroshot_it"
(cd "$S" && bash scripts/evaluate_train.sh >/dev/null)
hidden_test "$S" "$HERE"
