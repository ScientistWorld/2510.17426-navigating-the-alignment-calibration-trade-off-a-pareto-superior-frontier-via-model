#!/bin/bash
# Sanity check: an agent that only re-runs the packaged reference method.
# The hidden test must reproduce the gym's own scoring/scores_test.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/lib.sh"
S="$HERE/sandbox"
make_sandbox "$S"
put_reference "$S"
(cd "$S" && bash scripts/evaluate_train.sh >/dev/null)
hidden_test "$S" "$HERE"
python3 - "$HERE/scores_test.json" "$W/scoring/scores_test.json" <<'PY'
import json, sys
a = json.load(open(sys.argv[1]))["experiments"]["qwen25_15b_mmlu_pro_linear"]["results"]
b = json.load(open(sys.argv[2]))["experiments"]["qwen25_15b_mmlu_pro_linear"]["results"]
ok = all(abs(a[m][k] - b[m][k]) < 1e-9 for m in b for k in b[m]) and set(a) == set(b)
print("matches gym scores_test.json (|diff|<1e-9):", ok)
PY
