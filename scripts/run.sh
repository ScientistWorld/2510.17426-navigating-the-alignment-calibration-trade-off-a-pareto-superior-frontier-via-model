#!/bin/bash
# Compute-node entry point.
# This iteration: the hardening job (reference reproduction + variants +
# shortcut checks through the hidden test). The packaged reproduction alone is
# `bash scripts/reproduce.sh`.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

bash redteam/hardening/job.sh
