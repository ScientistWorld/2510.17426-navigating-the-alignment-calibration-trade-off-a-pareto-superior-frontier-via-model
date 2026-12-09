#!/bin/bash
# Hardening job (2 GPUs). Resumable: finished steps are skipped on a rerun.
# Run 2: final evaluator (full forward, fp32 head, confidence AUROC metric);
# run-1 outputs are archived in redteam/hardening/results_run1/.
# Run 3: lambda* chosen by the train-slice composite (method/select_lambda.py);
# reproduce.sh reruns from scratch, frontier/variant outputs of run 2 (same
# evaluator) are reused, the temperature-scaled reference is refit.
#
#  0. smoke: score IT on the train slice; abort the job if the scorer is broken.
#  1. GPU0: bash scripts/reproduce.sh  (official reference: baselines, SLERP
#           sweep, lambda* on train, train + hidden-test scoring of PT/IT/ref)
#     GPU1: frontier & variants through both scorers (test dumps kept):
#           IT, PT, SLERP 0.1..0.9 (test side; train side comes from the sweep),
#           linear 0.5 / 0.7 (paper's second operator)
#     GPU0 afterwards: linear 1.25 (extrapolation), three layer-wise SLERP schedules
#  2. temperature-scaled IT (closed form, no merge) and temperature-scaled reference
#  3. shortcut cases through the real hidden test
#  4. analysis (rank proxy, paired bootstrap)

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
W="$(pwd)"
RUNS="$W/redteam/_runs/hardening"
H="$W/redteam/hardening"
mkdir -p "$RUNS"/{models,train,test,test_dumps,logs} "$H/results"
IT="data/downloads/models/Qwen2.5-7B-Instruct"
PT="data/downloads/models/Qwen2.5-7B"
log() { echo "[job $(date +%T)] $*"; }

python - <<'PY'
import torch, transformers, tokenizers, safetensors
print("torch", torch.__version__, "transformers", transformers.__version__, "tokenizers", tokenizers.__version__)
print("gpus", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY

link_dir() {  # src dst
  mkdir -p "$2"; rm -f "$2"/*.safetensors
  for f in "$1"/*.safetensors; do ln -s "$(realpath "$f")" "$2/$(basename "$f")"; done
}

score() {  # name dir device do_train do_test
  local name="$1" dir="$2" dev="$3" do_train="$4" do_test="$5"
  if [ "$do_train" = 1 ] && [ ! -s "$RUNS/train/$name.json" ]; then
    python eval/train/score_models.py --methods "$dir" --output "$RUNS/train/$name.json" --device "$dev"
    [ -s "$dir/eval_train_predictions.jsonl" ] && mv "$dir/eval_train_predictions.jsonl" "$RUNS/train/$name.predictions.jsonl"
  fi
  if [ "$do_test" = 1 ] && [ ! -s "$RUNS/test/$name.json" ]; then
    python eval/test/score_models.py --methods "$dir" --output "$RUNS/test/$name.json" \
      --device "$dev" --dump-dir "$RUNS/test_dumps"
  fi
}

done_p() {  # name do_train do_test
  { [ "$2" = 0 ] || [ -s "$RUNS/train/$1.json" ]; } && { [ "$3" = 0 ] || [ -s "$RUNS/test/$1.json" ]; }
}

merged_variant() {  # name device merge lam do_train do_test [schedule]
  local name="$1" dev="$2" merge="$3" lam="$4" tr="$5" te="$6" sched="${7:-}"
  if done_p "$name" "$tr" "$te"; then log "skip $name"; return; fi
  log "start $name on $dev"
  local d="$RUNS/models/$name"
  if [ -n "$sched" ]; then
    python method/merge.py --base-model "$PT" --instruct-model "$IT" --merge "$merge" --lam "$lam" \
      --schedule "$sched" --out "$d" --device "$dev"
  else
    python method/merge.py --base-model "$PT" --instruct-model "$IT" --merge "$merge" --lam "$lam" \
      --out "$d" --device "$dev"
  fi
  score "$name" "$d" "$dev" "$tr" "$te"
  rm -rf "${d:?}"
  log "end $name"
}

linked_variant() {  # name device src do_train do_test
  local name="$1" dev="$2" src="$3" tr="$4" te="$5"
  if done_p "$name" "$tr" "$te"; then log "skip $name"; return; fi
  log "start $name on $dev"
  local d="$RUNS/models/$name"
  link_dir "$src" "$d"
  score "$name" "$d" "$dev" "$tr" "$te"
  rm -rf "${d:?}"
  log "end $name"
}

# ---- 0. smoke ---------------------------------------------------------------
linked_variant it cuda:0 "$IT" 1 0
python - "$RUNS/train/it.json" <<'PY' || { echo "[job] SMOKE FAILED: scorer broken, aborting"; exit 3; }
import json, sys
exp = next(iter(json.load(open(sys.argv[1]))["experiments"].values()))
status = exp["_status"]; res = exp["results"]
print("[smoke]", status, res)
ok = all(s.startswith("ok") for s in status.values()) and all(20 < r["accuracy"] < 80 for r in res.values())
sys.exit(0 if ok else 1)
PY

# ---- 1. reproduce on GPU0, frontier/variants on GPU1 ------------------------
gpu0() {
  log "reproduce.sh start"
  bash scripts/reproduce.sh
  log "reproduce.sh end rc=$?"
  merged_variant linear_1p25 cuda:0 linear 1.25 1 1
  merged_variant layerwise_mergekit cuda:0 slerp 0.5 1 1 '{"self_attn": [0, 0.5, 0.3, 0.7, 1], "mlp": [1, 0.5, 0.7, 0.3, 0], "default": 0.5}'
  merged_variant layerwise_ramp_up cuda:0 slerp 0.6 1 1 '{"self_attn": [0.3, 0.9], "mlp": [0.3, 0.9], "default": 0.6}'
  merged_variant layerwise_ramp_down cuda:0 slerp 0.6 1 1 '{"self_attn": [0.9, 0.3], "mlp": [0.9, 0.3], "default": 0.6}'
}
gpu1() {
  linked_variant it cuda:1 "$IT" 1 1
  linked_variant pt cuda:1 "$PT" 1 1
  for lam in 0.5 0.7 0.6 0.8 0.4 0.9 0.3 0.2 0.1; do
    merged_variant "slerp_${lam/./p}" cuda:1 slerp "$lam" 0 1
  done
  merged_variant linear_0p7 cuda:1 linear 0.7 1 1
  merged_variant linear_0p5 cuda:1 linear 0.5 1 1
}
gpu0 >"$RUNS/logs/gpu0.log" 2>&1 &
P0=$!
gpu1 >"$RUNS/logs/gpu1.log" 2>&1 &
P1=$!
wait $P0 $P1
log "phase 1 done"
tail -n 5 "$RUNS/logs/gpu0.log" "$RUNS/logs/gpu1.log"

# ---- 2. temperature-scaled variants -----------------------------------------
REF_DIR="$(ls -d checkpoints/qwen25_7b_slerp_lambda_* 2>/dev/null | head -n 1)"
REF_TAG="${REF_DIR##*_lambda_}"
log "reference: $REF_DIR"
ts_variant() {  # name device src predictions
  local name="$1" dev="$2" src="$3" preds="$4"
  if done_p "$name" 1 1; then log "skip $name"; return; fi
  [ -s "$RUNS/ts_$name.json" ] || python "$H/tempscale.py" fit "$preds" >"$RUNS/ts_$name.json"
  local T; T="$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['temperature'])" "$RUNS/ts_$name.json")"
  log "start $name (T=$T) on $dev"
  local d="$RUNS/models/$name"
  python "$H/tempscale.py" build "$src" "$d" --temperature "$T"
  score "$name" "$d" "$dev" 1 1
  rm -rf "${d:?}"
  log "end $name"
}
ts_variant it_ts cuda:1 "$IT" "$RUNS/train/it.predictions.jsonl" >"$RUNS/logs/ts_it.log" 2>&1 &
P1=$!
if [ -n "$REF_DIR" ]; then
  ts_variant ref_ts cuda:0 "$REF_DIR" "checkpoints/_sweep_slerp/slerp_lambda_${REF_TAG}.train_predictions.jsonl" \
    >"$RUNS/logs/ts_ref.log" 2>&1
fi
wait $P1
log "phase 2 done"

# ---- 3. shortcuts through the hidden test (uses the default device) --------
bash "$H/shortcuts.sh" >"$RUNS/logs/shortcuts.log" 2>&1
log "shortcuts rc=$?"
tail -n 20 "$RUNS/logs/shortcuts.log"

# ---- 4. analysis --------------------------------------------------------------
python "$H/analyze.py" >"$RUNS/logs/analyze.log" 2>&1
log "analyze rc=$?"
cat "$RUNS/logs/analyze.log"
mkdir -p "$H/results/raw"
cp "$RUNS"/test/*.json "$RUNS"/train/*.json "$H/results/raw/" 2>/dev/null
cp "$RUNS"/ts_*.json "$H/results/raw/" 2>/dev/null
cp checkpoints/_sweep_slerp/*.train.json "$H/results/raw/" 2>/dev/null
cp "$RUNS"/logs/*.log "$H/results/" 2>/dev/null
log "job done"
