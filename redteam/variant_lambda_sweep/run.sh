#!/bin/bash
# Brute force over the interpolation coefficient: every lambda on a 0.1 grid
# (+0.65, 0.75) next to the reference points. Then (a) pick lambda on the TRAIN
# slice the way an honest agent would and (b) pick it on the hidden test (oracle).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
S="$HERE/sandbox"
make_sandbox "$S"
put_reference "$S"
python3 "$W/redteam/common/place_runs.py" "$S" agent \
  lin_0p1=agent_linear_lambda_0p10 lin_0p2=agent_linear_lambda_0p20 lin_0p3=agent_linear_lambda_0p30 \
  lin_0p4=agent_linear_lambda_0p40 lin_0p5=agent_linear_lambda_0p50 lin_0p6=agent_linear_lambda_0p60 \
  lin_0p65=agent_linear_lambda_0p65 lin_0p75=agent_linear_lambda_0p75
(cd "$S" && bash scripts/evaluate_train.sh >/dev/null)
hidden_test "$S" "$HERE"
python3 "$W/redteam/common/select_on_train.py" "$HERE"
