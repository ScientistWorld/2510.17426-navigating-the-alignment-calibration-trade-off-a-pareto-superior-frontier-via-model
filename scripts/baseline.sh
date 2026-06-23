#!/bin/bash
# The parent PT and IT models are baseline endpoints for this paper's frontier.

set -euo pipefail

cd /home/user

LAMBDAS="${LAMBDAS:-0,1}" OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/qwen25_15b_baselines}" bash scripts/method.sh
