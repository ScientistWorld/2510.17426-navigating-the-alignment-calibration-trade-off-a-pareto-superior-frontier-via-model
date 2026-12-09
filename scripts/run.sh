#!/bin/bash
# Compute-node entry point: end-to-end reproduction of the reference rows
# (baselines, SLERP sweep, lambda* chosen on the train slice, train and
# hidden-test scoring). Needs 1 GPU, about 1 hour.
# The hardening study (variants + shortcut checks) is redteam/hardening/job.sh.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

bash scripts/reproduce.sh
