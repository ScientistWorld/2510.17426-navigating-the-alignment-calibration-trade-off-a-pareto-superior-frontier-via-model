#!/bin/bash
# End-to-end reproduction once data/models are available.

set -euo pipefail

cd /home/user

MMLU_PRO_LIMIT="${MMLU_PRO_LIMIT:-3000}" bash scripts/run.sh
