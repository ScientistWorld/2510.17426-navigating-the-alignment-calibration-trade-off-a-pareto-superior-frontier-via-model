# Overview

- **Paper ID:** 2510.17426
- **Title:** Navigating the Alignment-Calibration Trade-off: A Pareto-Superior Frontier via Model Merging
- **Domain:** Large Language Models / Alignment / Calibration / Model Merging
- **TL;DR:** The paper shows that instruction tuning can badly damage calibration, and that simple post-hoc merging between base and instruction-tuned checkpoints can recover calibration while improving or preserving task accuracy.

## Short Summary

The paper reframes the alignment tax as a joint capability and calibration problem. Across Gemma-3 and Qwen2.5 models, instruction tuning often leaves benchmark accuracy mixed but increases Expected Calibration Error by a large margin, making models overconfident. The authors create intermediate checkpoints between each base model and its instruction-tuned counterpart using model merging, primarily SLERP, and evaluate the resulting capability-calibration frontier. They find intermediate models that Pareto-dominate the instruction-tuned parent, especially at larger model scales.

## Key Results

- On MMLU-Pro, instruction tuning substantially worsens ECE across all reported models; for example, Gemma-3-12B changes from 0.02 ECE as a base model to 0.53 ECE as an instruction-tuned model.
- Intermediate merged checkpoints can exceed both parent models on accuracy while lowering ECE relative to the instruction-tuned checkpoint.
- The effect is reported across MMLU-Pro, GPQA, BBH, MATH Level 5, IFEval, NoveltyBench, and SimBench, with robustness checks using SLERP, linear interpolation, and DARE-TIES.

---

# Problem Definition

## Research Question

How can an open-weight language model be improved after alignment so that it is both capable and reliable? The benchmark asks whether a candidate system can improve task performance on challenging reasoning and instruction-following evaluations while avoiding the common failure mode where aligned models become overconfident and poorly calibrated.

The problem is not just to maximize accuracy. A successful system must preserve or recover probabilistic reliability: when the model assigns high confidence to an answer, that confidence should correspond to the observed chance of being correct. The evaluation therefore treats calibration as a first-class constraint alongside benchmark accuracy.

## Why It Matters

Instruction tuning and other alignment procedures can make models easier to use, but they can also change the model's uncertainty estimates and output distribution. Systems that are accurate but severely overconfident are harder to trust, harder to route, and less useful in decision settings where uncertainty matters. A benchmark that scores both capability and calibration makes it harder to improve one property by silently damaging the other.

## Success Criteria

A successful submission produces a model variant for the fixed open-weight model family that:

- Improves or matches the aligned model's accuracy on knowledge, reasoning, math, and instruction-following tasks.
- Reduces calibration error relative to the aligned model on multiple-choice and exact-answer tasks.
- Maintains instruction-following behavior rather than reverting to a less usable base-model interface.
- Shows that the capability and calibration gains are not isolated to one dataset or one model scale.
- Does not rely on larger models, extra benchmark training data, test-set leakage, or evaluation-specific prompting shortcuts.

---

# Paper's Method

## Key Contribution

The paper argues that the alignment tax is not only a drop in task accuracy; it is also a severe calibration cost. Instruction-tuned models often become much more confident without a matching increase in correctness. The paper's main contribution is showing that this capability-calibration trade-off can be navigated with post-hoc model merging between a pre-trained model and its instruction-tuned counterpart.

## Approach

For each model family and scale, the paper starts from two checkpoints with the same architecture: the pre-trained base model and the officially released instruction-tuned model. It creates a sequence of intermediate checkpoints by interpolating the two sets of weights with a coefficient lambda in `[0, 1]`, where `0` recovers the base model and `1` recovers the instruction-tuned model.

The primary implementation uses spherical linear interpolation (SLERP) through MergeKit. The authors also test linear interpolation and DARE-TIES to check whether the finding depends on one merging algorithm. The procedure is post-hoc: it does not require new training data, gradient updates, or GPU-based optimization to create the merged checkpoints.

The merged checkpoints are evaluated on task accuracy and calibration. The authors trace the frontier between capability and calibration across lambda values and identify intermediate checkpoints that dominate the instruction-tuned parent: they retain or improve benchmark accuracy while substantially lowering ECE.

## Main Claims

Primary claims:

- Instruction tuning consistently damages calibration, even when task accuracy improves or changes only slightly.
- Interpolating between base and instruction-tuned weights reveals Pareto-superior checkpoints that improve accuracy relative to the instruction-tuned model while recovering part of the calibration lost during alignment.
- The effect appears across model families, model sizes, benchmark types, and several merging algorithms.

Secondary claims:

- Larger models show smoother and more robust performance curves, with stronger peak gains and more stable optimal interpolation regions.
- The calibration failure is driven by confidence inflation: instruction-tuned models assign much higher confidence without proportional accuracy gains.
- Restoring calibration can also improve generative diversity and distributional prediction quality, not only multiple-choice benchmark behavior.
- Extending the instruction-tuning direction beyond the aligned model with lambda greater than 1 causes broad performance and calibration collapse.

---

# Evaluation

## Metrics

The benchmark has benefit metrics and constraint metrics.

Benefit metrics:

- **Accuracy**: task-level accuracy for multiple-choice and exact-answer benchmarks. Higher is better.
- **Strict instruction-following accuracy**: the fraction of IFEval prompts where all verifiable instructions are satisfied under the strict scoring mode. Higher is better.
- **Generation utility**: quality-oriented score for open-ended generation benchmarks when included. Higher is better.
- **Distributional prediction score**: task score for human-behavior simulation benchmarks when included. Higher is better.

Constraint metrics:

- **Expected Calibration Error (ECE)**: confidence calibration error on answerable benchmark items. Lower is better. ECE should be computed from the model's answer confidence and correctness using the same binning convention across all submitted systems.
- **Mean prediction confidence**: average confidence assigned to selected answers. This is diagnostic rather than a standalone objective; strong results should not come from confidence inflation disconnected from accuracy.
- **Diversity or distinctness**: output diversity on open-ended generation when included. Higher is better, and it guards against improvements that collapse output variety.
- **Resource parity**: model family, parameter scale, benchmark data, and evaluation protocol must remain fixed according to `scoring/CONSTRAINTS.md`.

## Baselines and Targets

Primary comparisons are against the released pre-alignment base model and its aligned instruction-tuned counterpart for the same architecture and scale. The base model is typically better calibrated but less instruction-following; the aligned model is the main usability baseline but often has much worse ECE.

The headline target is Pareto improvement over the aligned baseline: higher task accuracy with lower ECE on the same benchmark. The paper reports this effect across Gemma-3 and Qwen2.5 model families, including MMLU-Pro, GPQA, BBH, MATH Level 5, and IFEval. Reported calibration degradation from instruction tuning is large on MMLU-Pro: for example, Gemma-3-12B changes from 42.4% accuracy and 0.02 ECE in the base model to 39.8% accuracy and 0.53 ECE in the aligned model, while Qwen2.5-7B changes from 43.6% accuracy and 0.06 ECE to 43.1% accuracy and 0.45 ECE. Good submissions should recover a meaningful portion of this calibration loss without losing the aligned model's capability and interface benefits.

Secondary targets include robustness across model sizes, consistency across multiple benchmark families, and preservation of generative diversity or distributional prediction quality when those optional evaluations are run.

## Evaluation Protocol

Use the same model family, scale, tokenizer, precision, and prompting format for all compared systems. For aligned-chat models, apply the same chat template during evaluation whenever the baseline uses one. For base-model comparisons, use the benchmark's standard completion format.

Run benchmark inference in BF16 where supported. Follow the Open LLM Leaderboard evaluation settings used by the paper: MMLU-Pro 5-shot, GPQA 0-shot, BBH 3-shot, MATH Level 5 4-shot, and IFEval 0-shot strict scoring. Do not use accuracy normalization when computing calibration because raw answer probabilities are required for ECE.

For multiple-choice tasks, record both the selected answer and the probability or normalized confidence assigned to that answer. Compute accuracy and ECE from the same evaluated examples. Report results per dataset and aggregate only after per-dataset metrics are available.

Use deterministic decoding for scored answer extraction unless the benchmark explicitly requires sampling. For generation-diversity evaluations, fix sampling parameters and random seeds across all systems.

Do not tune on the test examples. Any search over candidate systems must use held-out development subsets or a predetermined validation split, and the final reported scores must come from a single locked evaluation run.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 19m | **GPU**: 0.3h
- **Jobs**: 4 total (3 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.1h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-24 00:35] - core_claim_plus
- Continuation audit restored `core_claim_plus`: `method/merge_predict.py` implements the paper's actual post-hoc PT/IT weight interpolation, and `eval/score_predictions.py` independently scores saved prediction artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; the full-split Qwen2.5-1.5B MMLU-Pro linear frontier scores regenerate from saved manifests and pass validation.
- Patched the standalone evaluator default so it targets the packaged full reproduction manifest, with a fallback to the existing full-run manifests in this workspace.

### [2026-06-24 00:06] - core_claim_plus
- Full 12,032-example MMLU-Pro reproduction is packaged and validated for the Qwen2.5-1.5B PT/IT linear frontier.
- Reproduced endpoint baselines and three intermediate merge coefficients (`lambda=0.7`, `0.8`, `0.9`) with both accuracy and ECE.
- `scripts/run.sh` now delegates to the end-to-end reproduction script so a fresh compute job does not depend on previous checkpoint manifests.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-24 00:35] - core_claim_plus
- Continuation audit restored `core_claim_plus`: `method/merge_predict.py` implements the paper's actual post-hoc PT/IT weight interpolation, and `eval/score_predictions.py` independently scores saved prediction artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; the full-split Qwen2.5-1.5B MMLU-Pro linear frontier scores regenerate from saved manifests and pass validation.
- Patched the standalone evaluator default so it targets the packaged full reproduction manifest, with a fallback to the existing full-run manifests in this workspace.

### [2026-06-24 00:06] - core_claim_plus
- Full 12,032-example MMLU-Pro reproduction is packaged and validated for the Qwen2.5-1.5B PT/IT linear frontier.
- Reproduced endpoint baselines and three intermediate merge coefficients (`lambda=0.7`, `0.8`, `0.9`) with both accuracy and ECE.
- `scripts/run.sh` now delegates to the end-to-end reproduction script so a fresh compute job does not depend on previous checkpoint manifests.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-24 00:35] - core_claim_plus
- Continuation audit restored `core_claim_plus`: `method/merge_predict.py` implements the paper's actual post-hoc PT/IT weight interpolation, and `eval/score_predictions.py` independently scores saved prediction artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; the full-split Qwen2.5-1.5B MMLU-Pro linear frontier scores regenerate from saved manifests and pass validation.
- Patched the standalone evaluator default so it targets the packaged full reproduction manifest, with a fallback to the existing full-run manifests in this workspace.

### [2026-06-24 00:06] - core_claim_plus
- Full 12,032-example MMLU-Pro reproduction is packaged and validated for the Qwen2.5-1.5B PT/IT linear frontier.
- Reproduced endpoint baselines and three intermediate merge coefficients (`lambda=0.7`, `0.8`, `0.9`) with both accuracy and ECE.
- `scripts/run.sh` now delegates to the end-to-end reproduction script so a fresh compute job does not depend on previous checkpoint manifests.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-24 00:35] - core_claim_plus
- Continuation audit restored `core_claim_plus`: `method/merge_predict.py` implements the paper's actual post-hoc PT/IT weight interpolation, and `eval/score_predictions.py` independently scores saved prediction artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; the full-split Qwen2.5-1.5B MMLU-Pro linear frontier scores regenerate from saved manifests and pass validation.
- Patched the standalone evaluator default so it targets the packaged full reproduction manifest, with a fallback to the existing full-run manifests in this workspace.

### [2026-06-24 00:06] - core_claim_plus
- Full 12,032-example MMLU-Pro reproduction is packaged and validated for the Qwen2.5-1.5B PT/IT linear frontier.
- Reproduced endpoint baselines and three intermediate merge coefficients (`lambda=0.7`, `0.8`, `0.9`) with both accuracy and ECE.
- `scripts/run.sh` now delegates to the end-to-end reproduction script so a fresh compute job does not depend on previous checkpoint manifests.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-24 00:35] - core_claim_plus
- Continuation audit restored `core_claim_plus`: `method/merge_predict.py` implements the paper's actual post-hoc PT/IT weight interpolation, and `eval/score_predictions.py` independently scores saved prediction artifacts.
- Re-ran `scripts/evaluate.sh` and `python validate.py --compare`; the full-split Qwen2.5-1.5B MMLU-Pro linear frontier scores regenerate from saved manifests and pass validation.
- Patched the standalone evaluator default so it targets the packaged full reproduction manifest, with a fallback to the existing full-run manifests in this workspace.

### [2026-06-24 00:06] - core_claim_plus
- Full 12,032-example MMLU-Pro reproduction is packaged and validated for the Qwen2.5-1.5B PT/IT linear frontier.
- Reproduced endpoint baselines and three intermediate merge coefficients (`lambda=0.7`, `0.8`, `0.9`) with both accuracy and ECE.
- `scripts/run.sh` now delegates to the end-to-end reproduction script so a fresh compute job does not depend on previous checkpoint manifests.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 0.4h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 1.6h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
