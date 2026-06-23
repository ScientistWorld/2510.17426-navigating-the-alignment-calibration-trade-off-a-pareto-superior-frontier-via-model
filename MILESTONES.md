# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-23 00:00] - core_claim
- Full 12,032-example MMLU-Pro run completed for Qwen2.5-1.5B PT, IT, and linear λ=0.7.
- The merged model improved accuracy over both parents and substantially reduced ECE relative to the instruction-tuned parent.

### [2026-06-23 00:00] - core_claim
- Continuation audit verified that `method/` performs real PT/IT weight interpolation and that `eval/` scores saved prediction artifacts independently.
- Fixed `scripts/reproduce.sh` so the end-to-end reproduction regenerates the full linear scoring frontier rather than depending on incremental checkpoint artifacts.

## Stop Justification
- Not stopped. Preparing an additional full-split frontier job for λ=0.8 and λ=0.9.
