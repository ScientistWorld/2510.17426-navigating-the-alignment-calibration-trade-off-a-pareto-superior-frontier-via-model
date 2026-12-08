#!/bin/bash
# TEMPORARY for the red-team audit iteration: runs redteam/run_all.sh.
# Restored to the packaged reproduction entry point at the end of the iteration.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1
bash redteam/run_all.sh
