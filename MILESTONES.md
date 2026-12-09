# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-12-09] - core_claim_plus (hardening, Qwen2.5-7B)
- The gym moved to Qwen2.5-7B with the paper's own MMLU-Pro protocol: Open LLM Leaderboard 5-shot prompt and SLERP following MergeKit. The hidden test now runs the submitted weights itself; see `HARDENING.md`.
- Hidden-test results (6,015 questions), compared with the paper's full split:
  - PT 43.36 / 0.063 (paper 43.55 / 0.063);
  - IT 44.79 / 0.314 (paper 43.07 / 0.451);
  - SLERP λ* = 0.5, chosen on the train slice: 45.55 / 0.146 (paper 45.48 / 0.148).
- The merge beats IT by +0.76 ± 0.37 accuracy and −0.168 ECE, and beats PT by +2.19 accuracy. This is the core claim (Pareto-superior to both parents) at the paper's scale.
- Beyond the core claim:
  - the whole λ = 0.1…0.9 SLERP frontier follows the paper's rows within a few tenths;
  - linear interpolation ties SLERP;
  - extrapolating past IT (λ = 1.25) collapses accuracy and calibration (43.62 / 0.435), as the paper reports for λ > 1.
- Jobs `a4a36c12-f37`, `14d2504a-eb6` and `17bc326b-ebb`. `scripts/run.sh` → `scripts/reproduce.sh` reproduces the reference end to end. `validate.py --compare` passes.

### [2026-06-24 10:17] - core_claim_plus
- Job `cb805347-827` completed the full 12,032-example Qwen2.5-1.5B MMLU-Pro frontier with category-matched 5-shot prompts.
- Refreshed `scores.json`, `scores_train.json`, and `scores_test.json`; `python validate.py --compare` passed.
- Confirmed the 5-shot frontier still supports the core claim: intermediate linear merges lower ECE versus the instruction-tuned endpoint, and lambda `0.9` also improves accuracy.

### [2026-06-24 09:50] - core_claim_plus
- Final verification found that the saved full-split scores were generated before the 5-shot MMLU-Pro prompt update, while the paper specifies a 5-shot setup.
- Kept the current milestone based on the completed full-split frontier, but submitted a protocol-refresh job so final scoring artifacts come from the packaged 5-shot reproduction path.
- Updated `scripts/reproduce.sh` so the 5-shot run refreshes `scores.json`, `scores_train.json`, and `scores_test.json` before validation.

### [2026-06-24 09:45] - core_claim_plus
- Kept the current milestone at `core_claim_plus` based on the already completed full-split linear frontier.
- Added category-matched 5-shot MMLU-Pro prompting from the validation split to align the packaged run more closely with the paper's stated Open LLM Leaderboard setup.
- Prepared a new GPU submission to regenerate the full Qwen2.5-1.5B linear frontier with the 5-shot prompt protocol.

### [2026-06-24 09:39] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Rephrased method-agnostic scoring guidance to describe the benchmark and artifact interface without exposing the paper method.
- Verified download endpoints, re-ran full/train/test evaluators, and confirmed `python validate.py --compare` passes.

### [2026-06-24 09:33] - core_claim_plus
- Audited the packaged reproduction and kept the milestone at `core_claim_plus`: saved full-split artifacts still reproduce the Qwen2.5-1.5B MMLU-Pro linear frontier.
- Generalized `eval/score_predictions.py` so manifests can provide explicit method names, and the evaluator now verifies prediction rows against the declared dataset before scoring.
- Regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`; all include accuracy, ECE, Brier score, macro category accuracy, and worst category accuracy and pass `python validate.py --compare`.

### [2026-06-24 00:35] - core_claim_plus
- Continuation audit restored `core_claim_plus`: `method/merge_predict.py` implements the paper's actual post-hoc PT/IT weight interpolation, and `eval/score_predictions.py` independently scores saved prediction artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; the full-split Qwen2.5-1.5B MMLU-Pro linear frontier scores regenerate from saved manifests and pass validation.
- Patched the standalone evaluator default so it targets the packaged full reproduction manifest, with a fallback to the existing full-run manifests in this workspace.

### [2026-06-24 00:06] - core_claim_plus
- Full 12,032-example MMLU-Pro reproduction is packaged and validated for the Qwen2.5-1.5B PT/IT linear frontier.
- Reproduced endpoint baselines and three intermediate merge coefficients (`lambda=0.7`, `0.8`, `0.9`) with both accuracy and ECE.
- `scripts/run.sh` now delegates to the end-to-end reproduction script so a fresh compute job does not depend on previous checkpoint manifests.

## Stop Justification
- Completed at milestone `core_claim_plus`.
