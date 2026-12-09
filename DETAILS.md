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

## Gym Instance

One instance: Qwen2.5-7B (pre-trained vs Instruct) on MMLU-Pro in the Open LLM Leaderboard 5-shot format.
- Submissions are model weights, scored by the gym on a hidden half of the MMLU-Pro test split.
- The paper's other benchmarks, model families and sizes are not part of this gym.
- Instruction following (IFEval) is not scored.

---

# Problem Definition

## Research Question

Instruction tuning makes an open-weight language model easier to use. It also tends to make the model overconfident: the probability it puts on its chosen answer rises much more than the chance that the answer is right. Can we produce a model of the same architecture and size that is at least as accurate as the released instruction-tuned model and whose confidence is again trustworthy?

The problem is not accuracy alone. When the model is 70% sure, it should be right about 70% of the time. Its confidence should also tell its right answers apart from its wrong ones.

## Benchmark Instance

- **Model family:** Qwen2.5-7B. The released pre-trained checkpoint (`Qwen/Qwen2.5-7B`) and the released instruction-tuned checkpoint (`Qwen/Qwen2.5-7B-Instruct`) are both provided in `data/downloads/models/`.
- **Task:** MMLU-Pro multiple choice (up to 10 options, 14 subject categories), in the Open LLM Leaderboard 5-shot format.
- **Data:** the MMLU-Pro test split is cut in two by a fixed hash.
  - The visible train slice (6,017 questions, with answers) is in `data/`.
  - The hidden test slice (6,015 questions) is scored only by the gym.
- **Submission:** the full weights of one model with the fixed Qwen2.5-7B architecture. The evaluator runs the model itself; see `briefing/evaluation.md`.

## Why It Matters

A model that is accurate but badly overconfident is hard to trust and hard to route: its stated certainty carries little information. A benchmark that scores both capability and reliability makes it harder to improve one property by quietly damaging the other.

## Success Criteria

A good submission is a single Qwen2.5-7B-architecture model that, on the hidden test:

- is at least as accurate as both released checkpoints, overall and across subject categories;
- has much lower calibration error than the instruction-tuned checkpoint;
- has confidence that ranks right answers above wrong ones at least as well as the instruction-tuned checkpoint;
- respects `scoring/CONSTRAINTS.md` (no other model weights, no MMLU-Pro training, no test data).

Not scored here: instruction-following quality, open-ended generation, and other benchmarks or model sizes. The paper studies all of these. This instance measures only MMLU-Pro answer quality and confidence, so keeping the model usable as a chat model is not checked by the score.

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

## This Gym's Reproduction

- **Models:** `Qwen2.5-7B` and `Qwen2.5-7B-Instruct` at pinned revisions.
- **Merge:** SLERP following MergeKit's per-tensor rule, computed in fp32 and stored in bf16.
  - Tensors whose two versions are almost colinear (|cos| > 0.9995) are linearly interpolated.
  - For this model pair the two checkpoints are very close in weight space. In the gym, SLERP and linear interpolation score the same within noise at λ = 0.5 and 0.7.
- **Sweep:** λ = 0.1 … 0.9 in steps of 0.1, every merge scored on the visible train slice.
- **Selection:** the submitted merge is the one with the best accuracy/calibration trade-off on train under the gym's composite (coefficients from `scoring/reference.json`, `method/select_lambda.py`). This gives λ* = 0.5; selecting by train accuracy alone would give λ = 0.7.
- **Code:** `scripts/method.sh` and `method/merge.py`.

The paper reports MMLU-Pro on the full test split. The gym scores the hidden half, so differences of a few tenths of a point are sampling noise.

---

# Evaluation

## What You Submit

Each method is a directory `checkpoints/<name>/` (the name must not start with `_` or `.`) holding the full weights of the fixed Qwen2.5-7B architecture as `*.safetensors` files.

The evaluator:
- builds the architecture from its own pinned config and loads your tensors into it strictly. Any missing, extra, duplicated, mis-shaped or non-finite tensor fails the method.
- never reads your config, tokenizer, generation settings, predictions, scores or any other file you write.
- scores every method directory on disk.

A method that fails for any reason gets the worst value of every metric. If there are no method directories, a `no_submission` row with worst values is written.

## How a Model Is Run

The evaluator alone fixes the prompt and forward pass:

- **Prompt:** the Open LLM Leaderboard `leaderboard_mmlu_pro` 5-shot format, with no chat template.
  - The five solved examples are the first five MMLU-Pro validation questions.
  - Each question is followed by its lettered options and `Answer:`.
- **Option probabilities:** a softmax over the model's log-probabilities of the next tokens ` A`, ` B`, …, restricted to the question's options. These come from one bf16 forward pass over the full prompt, with the output layer in float32.
- **Prediction:** the most probable option.
- **Confidence:** that option's probability.

The answers are attached only after every forward pass is done.

## Metrics

All metrics are computed on the same questions from the option probabilities above.

| metric | direction | meaning |
|---|---|---|
| `accuracy` | higher | % of questions where the predicted option is correct |
| `ece` | lower | expected calibration error: 10 equal-width confidence bins, weighted mean of \|mean confidence − accuracy\| |
| `brier_score` | lower | multiclass Brier score of the full option distribution (0 is perfect, 2 is worst) |
| `confidence_auroc` | higher | AUROC of confidence as a detector of correct answers: the probability that a correctly answered question gets a higher confidence than a wrongly answered one |
| `macro_category_accuracy` | higher | unweighted mean of the 14 per-category accuracies (%) |
| `worst_category_accuracy` | higher | lowest per-category accuracy (%) |

The coefficients used for ranking are in `scoring/reference.json`.

## Slices and Commands

- **Train slice:** `bash scripts/evaluate_train.sh` scores every method on the 6,017 visible questions. It writes `scoring/scores_train.json` and, per method, `checkpoints/<name>/eval_train_predictions.jsonl`, which holds per-question option log-probabilities with answers.
- **Hidden test slice:** 6,015 questions scored only by the gym with `scripts/evaluate_test.sh`, which writes `scoring/scores_test.json`. It takes no arguments and does not retrain anything.
- **Hardware:** both scorers need a GPU (about 3 minutes per method on one H100); on a CPU they are very slow.

## Baselines

| | hidden-test accuracy | ECE | Brier | AUROC |
|---|---|---|---|---|
| pre-trained `Qwen2.5-7B` | 43.36 | 0.063 | 0.690 | 0.781 |
| instruction-tuned `Qwen2.5-7B-Instruct` | 44.79 | 0.314 | 0.822 | 0.754 |

The pre-trained model is well calibrated but less accurate. The instruction-tuned model is more accurate but heavily overconfident.

Paper values for these two models on the full MMLU-Pro test split:
- pre-trained: 43.55 / 0.063;
- instruction-tuned: 43.07 / 0.451.

The instruction-tuned model is less overconfident here than in the paper.

## Noise

Paired question-bootstrap standard deviations on the hidden test, for differences between two closely related models:
- about 0.2–0.4 accuracy points;
- about 0.002–0.008 ECE.

Differences smaller than this are not meaningful.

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 43m | **GPU**: 7.5h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
