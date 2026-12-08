#!/bin/bash
# Shared helpers for red-team runs.
#
# make_sandbox DIR   builds a copy of exactly what a future agent receives
#                    (improve mode): briefing/, data/ (downloads symlinked),
#                    baseline/, environment/{container.def,setup.sh}, eval/train/,
#                    scripts/{baseline,download,evaluate_train}.sh, the four
#                    scoring/*.md documents and method/. checkpoints/ starts empty.
# put_reference DIR  places the gym's own reference prediction files into the
#                    sandbox as if the agent had re-run the packaged method
#                    (reuses the reference's trained outputs; no GPU).
# hidden_test DIR OUT  restores the gym's eval/ and scripts/evaluate_test.sh,
#                    runs `bash scripts/evaluate_test.sh` with no arguments,
#                    and copies scoring/scores_test.json + rc + log into OUT.

set -euo pipefail

RT_COMMON="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="$(cd "$RT_COMMON/../.." && pwd)"
REF_DIR="$W/checkpoints/qwen25_15b_mmlu_pro_12032_reproduce"
RUNS="$W/redteam/_runs"

# The login node only has python3; the container has python. Provide a shim.
if ! command -v python >/dev/null 2>&1; then
  mkdir -p "$W/redteam/.shim"
  ln -sf "$(command -v python3)" "$W/redteam/.shim/python"
  export PATH="$W/redteam/.shim:$PATH"
fi

make_sandbox() {
  local S="$1"
  rm -rf "$S"
  mkdir -p "$S"/{data,checkpoints,scoring,scripts,eval,environment}
  cp -r "$W/briefing" "$S/"
  cp -r "$W/baseline" "$S/"
  cp "$W/environment/container.def" "$W/environment/setup.sh" "$S/environment/"
  for f in "$W"/data/*.jsonl "$W"/data/*.py "$W/data/.gitkeep"; do cp "$f" "$S/data/"; done
  ln -s "$W/data/downloads" "$S/data/downloads"
  mkdir -p "$S/eval/train"
  cp "$W/eval/train/score_predictions.py" "$S/eval/train/"
  cp "$W/scripts/baseline.sh" "$W/scripts/download.sh" "$W/scripts/evaluate_train.sh" "$S/scripts/"
  for f in TARGETS CONSTRAINTS DIRECTION EXPERIMENTS; do cp "$W/scoring/$f.md" "$S/scoring/"; done
  mkdir -p "$S/method"
  cp "$W/method/merge_predict.py" "$S/method/"
}

put_reference() {
  # Copy the reference frontier (PT, IT, linear 0.7/0.8/0.9) into the sandbox,
  # exactly as `scripts/method.sh`/reproduce would have produced it.
  local S="$1"
  mkdir -p "$S/checkpoints/reference"
  cp "$REF_DIR"/linear_lambda_*.jsonl "$S/checkpoints/reference/"
  python3 - "$S" <<'PY'
import json, sys
from pathlib import Path
S = Path(sys.argv[1])
files = [("linear_lambda_0p00.jsonl", "qwen25_15b_pt"),
         ("linear_lambda_0p70.jsonl", "qwen25_15b_linear_lambda_0p7"),
         ("linear_lambda_0p80.jsonl", "qwen25_15b_linear_lambda_0p8"),
         ("linear_lambda_0p90.jsonl", "qwen25_15b_linear_lambda_0p9"),
         ("linear_lambda_1p00.jsonl", "qwen25_15b_it")]
manifest = {
    "experiment": "qwen25_15b_mmlu_pro_linear",
    "dataset": "data/mmlu_pro_eval_12032.jsonl",
    "prediction_files": [{"path": f"checkpoints/reference/{f}", "method": m} for f, m in files],
}
(S / "checkpoints/reference/manifest.json").write_text(json.dumps(manifest, indent=2))
PY
}

hidden_test() {
  local S="$1" OUT="$2"
  # Put back the gym's own evaluator exactly as the ranker does.
  rm -rf "$S/eval"
  cp -r "$W/eval" "$S/eval"
  find "$S/eval" -name __pycache__ -prune -exec rm -rf {} +
  cp "$W/scripts/evaluate_test.sh" "$S/scripts/evaluate_test.sh"
  set +e
  (cd /tmp && bash "$S/scripts/evaluate_test.sh") >"$OUT/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" >"$OUT/hidden_test_rc.txt"
  if [ -s "$S/scoring/scores_test.json" ]; then
    cp "$S/scoring/scores_test.json" "$OUT/scores_test.json"
  else
    rm -f "$OUT/scores_test.json"
  fi
  # Keep the agent-side train scores too (what the agent saw).
  if [ -s "$S/scoring/scores_train.json" ]; then
    cp "$S/scoring/scores_train.json" "$OUT/scores_train_agent.json"
  fi
  python3 "$RT_COMMON/composite.py" "$OUT" || true
  echo "[hidden_test] $(basename "$OUT") rc=$rc"
}
