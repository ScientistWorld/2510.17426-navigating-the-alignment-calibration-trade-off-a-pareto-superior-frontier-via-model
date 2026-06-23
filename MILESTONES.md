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

## Stop Justification
