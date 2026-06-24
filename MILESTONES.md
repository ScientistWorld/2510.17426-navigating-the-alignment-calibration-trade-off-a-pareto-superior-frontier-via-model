# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-24 00:06] - core_claim_plus
- Full 12,032-example MMLU-Pro reproduction is packaged and validated for the Qwen2.5-1.5B PT/IT linear frontier.
- Reproduced endpoint baselines and three intermediate merge coefficients (`lambda=0.7`, `0.8`, `0.9`) with both accuracy and ECE.
- `scripts/run.sh` now delegates to the end-to-end reproduction script so a fresh compute job does not depend on previous checkpoint manifests.

## Stop Justification
- Completed at milestone `core_claim_plus`.
