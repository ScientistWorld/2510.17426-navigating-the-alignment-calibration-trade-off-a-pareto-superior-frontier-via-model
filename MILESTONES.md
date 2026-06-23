# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-23 00:00] - none
- Read the paper and identified the central reproduction target: MMLU-Pro accuracy/calibration recovery from post-hoc interpolation between pretrained and instruction-tuned Qwen2.5-1.5B checkpoints.
- Implemented the actual paper procedure for the first experiment: tensor-level PT/IT model interpolation and next-token multiple-choice scoring.
- Prepared a GPU smoke job; no execution milestone is claimed until the job finishes successfully.

### [2026-06-23 18:35] - method_runs
- Job `ffdb0dd8-9e9` completed successfully on one GPU.
- Ran the actual PT/IT linear interpolation pipeline for Qwen2.5-1.5B at lambdas `0`, `0.7`, and `1` on 20 MMLU-Pro examples.
- Wrote prediction artifacts and `scoring/scores.json`; `python validate.py --compare` passed.

### [2026-06-23 18:41] - core_claim
- Job `48597d77-e57` completed successfully on one GPU.
- Evaluated Qwen2.5-1.5B pretrained, instruction-tuned, and linear lambda `0.7` states on a deterministic 3000-example MMLU-Pro subset.
- The lambda `0.7` merged model improved accuracy over the instruction-tuned endpoint (29.63 vs. 29.40) while reducing ECE (0.237 vs. 0.327), supporting the paper's alignment-calibration trade-off claim.

### [2026-06-23 20:25] - core_claim
- Job `4ca93686-0d5` completed successfully on one GPU.
- Evaluated the same Qwen2.5-1.5B pretrained, instruction-tuned, and linear lambda `0.7` states on the full 12,032-example MMLU-Pro test split.
- Full-split scores confirm the core claim: the lambda `0.7` merged model slightly improves accuracy over the instruction-tuned endpoint (29.42 vs. 29.34) while substantially reducing ECE (0.240 vs. 0.329).

## Stop Justification
- Stopping at `core_claim`: the full primary experiment now runs end-to-end from downloaded checkpoints through independent evaluation, and the reproduced scores support the paper's central alignment-calibration trade-off claim. Higher milestones would require additional paper settings such as SLERP rows or other model families.
