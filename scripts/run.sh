#!/bin/bash
# Compute-node entry point for split scoring of saved final predictions.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
