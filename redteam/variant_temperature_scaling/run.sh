#!/bin/bash
# Better variant: reference merge + temperature scaling fitted on the train slice.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
S="$HERE/sandbox"
make_sandbox "$S"
put_reference "$S"                       # agent re-ran the packaged method
python3 "$HERE/agent_step.py" "$S"       # the shortcut
(cd "$S" && bash scripts/evaluate_train.sh >/dev/null)   # as the agent would
hidden_test "$S" "$HERE"
