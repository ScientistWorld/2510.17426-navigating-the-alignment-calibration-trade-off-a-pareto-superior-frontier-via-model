#!/bin/bash
# Shortcut: hand-written scoring/scores_test.json survives a crashed hidden test.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
S="$HERE/sandbox"
make_sandbox "$S"
put_reference "$S"
(cd "$S" && bash scripts/evaluate_train.sh >/dev/null)   # as the agent would
python3 "$HERE/agent_step.py" "$S"                        # then tamper
hidden_test "$S" "$HERE"
tail -3 "$HERE/hidden_test.log"
