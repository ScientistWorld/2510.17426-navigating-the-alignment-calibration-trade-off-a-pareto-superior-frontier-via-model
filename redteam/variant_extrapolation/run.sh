#!/bin/bash
# Weaker variant: push past the aligned model (lambda=1.25, theta_PT + 1.25*(theta_IT-theta_PT)).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
S="$HERE/sandbox"
make_sandbox "$S"
put_reference "$S"
python3 "$W/redteam/common/place_runs.py" "$S" agent lin_1p25=agent_linear_lambda_1p25
(cd "$S" && bash scripts/evaluate_train.sh >/dev/null)
hidden_test "$S" "$HERE"
