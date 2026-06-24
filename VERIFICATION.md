# Verification Report

## Initial Assessment

The workspace contained a working `core_claim_plus` reproduction and a reusable evaluator. During final verification, the saved full-split artifacts were found to predate the 5-shot MMLU-Pro prompt path required by the paper protocol, so a protocol-refresh job was submitted before final sign-off.

## Issues Found

- Minor: `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` used solution-specific wording in files that should remain method-agnostic or method-safe.
- Minor: generated scheduler logs were tracked from earlier runs.
- Resolved critical issue: the saved full-split score artifacts were generated with the earlier zero-shot prompt template, while the paper specifies a 5-shot MMLU-Pro setup.

## Fixes Applied

- Rephrased `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` to describe the benchmark task and artifact interface without exposing the paper method.
- Verified that committed evaluator code reads method outputs and does not import from `method/`.
- Verified that `scripts/download.sh` uses portable `data/downloads/` paths and has real fetches for the required model and dataset resources.
- The live mount prevented restoring unrelated environment-owned root/log placeholders on disk, so those pre-existing artifacts were isolated from the verification commit while leaving only reproducibility files staged.
- Re-ran the standalone evaluator, train/test evaluators, and `python validate.py --compare`.
- Updated `scripts/reproduce.sh` so the 5-shot reproduction refreshes `scores.json`, `scores_train.json`, and `scores_test.json` before validation.
- Added `jobs/` to `.gitignore` and removed generated scheduler logs from the tracked index.
- Ran job `cb805347-827`, which produced a manifest with `n_shots: 5`, five 12,032-row prediction files, refreshed public/train/test scores, and passed `python validate.py --compare`.

## Final Judgment

The workspace is ready to serve as a research gym. From-scratch agents can understand the problem from the method-agnostic files and reuse the evaluator with any method that emits the documented prediction artifacts. Improve-mode agents can build on the reproduced method and compare against a nontrivial accuracy/calibration scoring suite. The final 5-shot scores support the paper's core claim on Qwen2.5-1.5B MMLU-Pro: intermediate linear merges reduce ECE relative to the instruction-tuned endpoint, and lambda `0.9` also improves accuracy.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: reproduction covers the Qwen2.5-1.5B MMLU-Pro linear frontier rather than the full paper-wide matrix of model families, datasets, and merge methods.
