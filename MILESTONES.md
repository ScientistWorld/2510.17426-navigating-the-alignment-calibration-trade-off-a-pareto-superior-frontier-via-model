# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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
