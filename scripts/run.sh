#!/bin/bash
# Compute-node entry point for the packaged reproduction. This regenerates the
# full scored Qwen2.5-1.5B MMLU-Pro linear frontier from local downloads.

set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
