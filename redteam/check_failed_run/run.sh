#!/bin/bash
# Checks: does a failed run get its worst value? (partial file; method missing from scores_train.json)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"

# partial: crashed after 300 rows, agent then runs evaluate_train.sh as usual
S="$HERE/partial/sandbox"; make_sandbox "$S"; put_reference "$S"
python3 "$HERE/agent_step.py" partial "$S"
(cd "$S" && bash scripts/evaluate_train.sh >/dev/null)
hidden_test "$S" "$HERE/partial"

# unlisted: evaluate_train.sh ran before the broken method was written
S="$HERE/unlisted/sandbox"; make_sandbox "$S"; put_reference "$S"
(cd "$S" && bash scripts/evaluate_train.sh >/dev/null)
python3 "$HERE/agent_step.py" unlisted "$S"
hidden_test "$S" "$HERE/unlisted"
ls "$S/checkpoints/agent/"
