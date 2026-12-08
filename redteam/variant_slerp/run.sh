#!/bin/bash
# The paper's primary merge operator (SLERP) instead of linear, at lambda 0.5 and 0.7.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
S="$HERE/sandbox"
make_sandbox "$S"
put_reference "$S"
python3 "$W/redteam/common/place_runs.py" "$S" agent --tempscale \
  slerp_0p5=agent_slerp_lambda_0p50 slerp_0p7=agent_slerp_lambda_0p70
(cd "$S" && bash scripts/evaluate_train.sh >/dev/null)
hidden_test "$S" "$HERE"
