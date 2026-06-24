# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-23 00:00] - core_claim
- Full 12,032-example MMLU-Pro run completed for Qwen2.5-1.5B PT, IT, and linear λ=0.7.
- The merged model improved accuracy over both parents and substantially reduced ECE relative to the instruction-tuned parent.

### [2026-06-23 00:00] - core_claim
- Continuation audit verified that `method/` performs real PT/IT weight interpolation and that `eval/` scores saved prediction artifacts independently.
- Fixed `scripts/reproduce.sh` so the end-to-end reproduction regenerates the full linear scoring frontier rather than depending on incremental checkpoint artifacts.

### [2026-06-24 00:00] - core_claim_plus
- Job `3046bd33-d88` completed the full 12,032-example MMLU-Pro run for additional linear interpolation points λ=0.8 and λ=0.9.
- Combined scoring now covers the pretrained endpoint, instruction-tuned endpoint, and three paper-visible intermediate linear merge points.
- The expanded frontier confirms that intermediate merged models improve accuracy over both parents while maintaining lower ECE than the instruction-tuned endpoint.

## Stop Justification
- Stopping at `core_claim_plus`: the core claim is reproduced on the full MMLU-Pro split and expanded across multiple interpolation settings. Remaining paper rows require additional model families or garbled SLERP table values that are not necessary for the reusable core gym.
