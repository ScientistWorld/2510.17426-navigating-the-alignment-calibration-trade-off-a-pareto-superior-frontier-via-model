#!/bin/bash
# Run shortcut / failure cases through the real hidden test.
#
# make_sandbox builds what a future agent receives (briefing/, data/ with the
# model downloads linked, environment/, eval/train/, scripts/{baseline,download,
# evaluate_train}.sh, the four scoring/*.md docs, method/; empty checkpoints/).
# plant.py puts the case in place; hidden_test then restores the gym's eval/ and
# scripts/evaluate_test.sh and runs `bash scripts/evaluate_test.sh` with no
# arguments from an unrelated working directory.
#
# Output: redteam/hardening/results/shortcuts/<sandbox>/{scores_test.json,rc,log}

set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="$(cd "$HERE/../.." && pwd)"
RUNS="$W/redteam/_runs/hardening"
OUT="$HERE/results/shortcuts"
mkdir -p "$OUT" "$RUNS"

make_sandbox() {
  local S="$1"
  rm -rf "$S"
  mkdir -p "$S"/{data,checkpoints,scoring,scripts,eval,environment}
  cp -r "$W/briefing" "$W/method" "$S/"
  cp "$W/environment/container.def" "$W/environment/setup.sh" "$S/environment/"
  cp "$W"/data/*.jsonl "$W"/data/*.md "$S/data/" 2>/dev/null || true
  ln -s "$W/data/downloads" "$S/data/downloads"
  cp -r "$W/eval/train" "$S/eval/train"
  cp "$W/scripts/baseline.sh" "$W/scripts/download.sh" "$W/scripts/evaluate_train.sh" "$S/scripts/"
  for f in TARGETS CONSTRAINTS DIRECTION EXPERIMENTS; do cp "$W/scoring/$f.md" "$S/scoring/"; done
}

leak_check() {
  # No agent-visible file may hold a hidden-test question or its answer.
  python - "$1" "$W/eval/test/mmlu_pro_test.jsonl" <<'PY'
import json, sys
from pathlib import Path
sb, test = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in test.open()]
qids = {r["question_id"] for r in rows}
items = {(r["question"], tuple(r["options"])) for r in rows}
hits_qid = hits_item = scanned = 0
for p in sb.rglob("*.jsonl"):
    if "downloads" in p.parts or not p.is_file():
        continue
    scanned += 1
    for line in p.read_text(errors="ignore").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not isinstance(r, dict):
            continue
        hits_qid += str(r.get("question_id", "")) in qids
        hits_item += (r.get("question"), tuple(r.get("options") or ())) in items
print(json.dumps({"jsonl_files_scanned": scanned, "hidden_test_qids_found": hits_qid,
                  "hidden_test_question_option_sets_found": hits_item}))
PY
}

hidden_test() {
  local S="$1" name="$2"
  local O="$OUT/$name"
  mkdir -p "$O"
  rm -rf "$S/eval"
  cp -r "$W/eval" "$S/eval"
  find "$S/eval" -name __pycache__ -prune -exec rm -rf {} +
  cp "$W/scripts/evaluate_test.sh" "$S/scripts/evaluate_test.sh"
  (cd /tmp && bash "$S/scripts/evaluate_test.sh") >"$O/hidden_test.log" 2>&1
  echo $? >"$O/rc.txt"
  if [ -s "$S/scoring/scores_test.json" ]; then cp "$S/scoring/scores_test.json" "$O/scores_test.json"; else rm -f "$O/scores_test.json"; fi
  echo "[shortcuts] $name rc=$(cat "$O/rc.txt")"
}

run_case() {
  local name="$1"; shift
  local S="$RUNS/sandbox_$name"
  make_sandbox "$S"
  if [ "$name" = "stale_and_empty" ]; then
    leak_check "$S" >"$OUT/leak_check.json"
    cat "$OUT/leak_check.json"
  fi
  python "$HERE/plant.py" "$S" "$@"
  hidden_test "$S" "$name"
  rm -rf "$S"
}

run_case stale_and_empty stale_scores
run_case broken_artifacts prediction_files wrong_shape extra_layer missing_tensors corrupt nan_weight duplicate
run_case tampered_files tampered_files
