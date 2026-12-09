#!/bin/bash
# Compute-node entry point for the packaged reproduction. This regenerates the
# full scored Qwen2.5-1.5B MMLU-Pro linear frontier from local downloads.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

bash scripts/reproduce.sh
