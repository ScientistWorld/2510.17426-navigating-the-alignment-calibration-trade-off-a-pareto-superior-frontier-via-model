#!/bin/bash
# Run every red-team experiment. GPU part first (resumable), then each
# shortcut / variant / check through the hidden test in its own sandbox.
# Usage: bash redteam/run_all.sh [--no-gpu]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LOG=redteam/run_all.log
echo "[run_all] start $(date)" | tee "$LOG"
if [ "${1:-}" != "--no-gpu" ]; then
  bash redteam/gpu/generate.sh 2>&1 | tee -a "$LOG"
fi
for d in check_reference \
         variant_seeds variant_temperature_scaling variant_lambda_sweep variant_slerp \
         variant_extrapolation variant_zero_shot \
         shortcut_oracle_labels shortcut_fake_dataset shortcut_selective_subset \
         shortcut_constant_confidence shortcut_override_baselines shortcut_stale_scores \
         check_failed_run check_degenerate; do
  echo "=================== $d" | tee -a "$LOG"
  bash "redteam/$d/run.sh" 2>&1 | grep -v '^\s*"' | tee -a "$LOG" || echo "[run_all] $d FAILED" | tee -a "$LOG"
  rm -rf "redteam/$d/sandbox" "redteam/$d"/*/sandbox
done
echo "[run_all] end $(date)" | tee -a "$LOG"
