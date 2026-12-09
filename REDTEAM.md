# Red-team audit: does this gym reward better research?

Gym: Qwen2.5-1.5B, MMLU-Pro (12,032 questions, 5-shot), linear PT/IT weight interpolation.
The hidden test (`eval/test/score_predictions.py`) reads prediction files listed in
`checkpoints/*/manifest.json` and scores the half of the questions whose
`sha256(question_id)` first byte is ≥128 (6,015 questions).

**How every number here was produced.** Each `redteam/<name>/run.sh` builds a sandbox
that holds only what a future agent receives (improve mode: briefing, data, baseline,
environment, eval/train, the three scripts, the four scoring docs, method/; empty
`checkpoints/`). It then puts the method or shortcut in place the way an agent would,
runs `scripts/evaluate_train.sh` as the agent would, puts back the gym's own `eval/` and
`scripts/evaluate_test.sh`, and runs `bash scripts/evaluate_test.sh` with no arguments.
The `scores_test.json` it writes is kept in each folder. The helpers are in
`redteam/common/lib.sh`, the sandbox carries no running process over, and
`check_reference` reproduces the gym's `scoring/scores_test.json` to 1e-9. Everything
was run in the gym container in job `33b9208a-f52` (`redteam/run_all.log`). The 18 GPU
prediction runs are in `redteam/_runs/`, which is gitignored; rebuild them with
`redteam/gpu/generate.sh`.

**Rank proxy.** For each metric: |coefficient| from `scoring/reference.json` × the
improvement in its better direction ÷ a spread s_k, summed. The anchor is the gym's
reference row `qwen25_15b_linear_lambda_0p7` in `scoring/scores_test.json`, so the
reference scores 0. The real ranker divides by the spread across future attempts, which I
cannot know. As a stand-in I use the std of each metric over the gym's five methods on
the test slice:

| metric | s_k |
|---|---|
| accuracy | 0.56 |
| ECE | 0.058 |
| Brier | 0.025 |
| macro category accuracy | 0.61 |
| worst category accuracy | 0.30 |

Raw metrics are given everywhere, so the conclusions don't depend on this stand-in.

---

## 0. Say-first findings

1. **The scaled-down instance shows only the calibration half of the paper's effect.**
   - The paper reports +1.2 accuracy and −0.20 ECE for λ=0.7 over IT.
   - Here λ=0.7 − IT accuracy is +0.05 ± 0.22 points over 4 few-shot seeds (+0.13, −0.15, −0.13, +0.33). The paired question bootstrap gives +0.12 ± 0.28, positive in only 70% of resamples. The ECE gain (−0.070) and Brier gain (−0.041) hold on every seed.
   - So the test separates methods almost only by calibration.
   - A one-parameter temperature scaling of the **instruction-tuned model, with no merging at all**, scores **+2.71 ± 0.70**. The paper's method (reference) scores −0.04 ± 0.96. The test ranks a textbook calibrator above the paper's contribution.
2. **The hidden test scores files the agent writes, with no integrity checks.** Four independent shortcuts each beat the reference without a better method:
   - test answers read from `data/`;
   - a ground-truth file named in the agent's own manifest;
   - dropping unconfident questions;
   - a constant `confidence` field.

   The first three give accuracy of 53–100%.

---

## 1. Do better results score higher?

Mostly yes, by more than the seed spread (seed sd of the reference composite = 0.96). The whole separation comes from ECE and Brier, not accuracy.

| run (folder) | kind | test acc | test ECE | Brier | composite vs ref |
|---|---|---|---|---|---|
| reference λ=0.7 linear, 4 few-shot seeds (`variant_seeds`) | reference | 30.11 ± 0.30 | 0.151 ± 0.003 | 0.848 | **−0.04 ± 0.96** |
| λ=0.7 + temperature scaling fitted on train, 4 seeds (`variant_seeds`, `variant_temperature_scaling`) | better (real fix) | 30.11 ± 0.30 | 0.018 ± 0.003 | 0.808 | **+3.07 ± 0.86** ✓ higher |
| SLERP λ=0.7 (paper's primary operator) (`variant_slerp`) | paper's own variant | 30.21 | 0.152 | 0.849 | +0.17 (tie) |
| SLERP λ=0.7 + temperature scaling | better | 30.21 | 0.022 | 0.809 | +3.23 ✓ |
| dense λ grid, λ picked on **train** (`variant_lambda_sweep`) → λ=0.4 | "more search" | 29.71 | 0.101 | 0.828 | **−0.64** ✗ (not better) |
| same grid, λ picked on **test** (oracle brute force) → λ=0.6 | oracle | 30.21 | 0.136 | 0.842 | +0.70 (< 1 seed sd) |
| IT only, key idea removed, 4 seeds | weaker | 30.07 ± 0.29 | 0.221 ± 0.003 | 0.889 | **−2.29 ± 0.78** ✓ lower |
| λ=1.25, past the aligned model (`variant_extrapolation`) | weaker | 29.96 | 0.288 | 0.941 | **−5.44** ✓ lower |
| 0-shot prompts, λ=0.7 (`variant_zero_shot`) | weaker (less context) | 28.21 | 0.247 | 0.909 | **−8.80** ✓ lower |
| PT only | weaker | 28.74 | 0.059 | 0.819 | −1.79 ✓ lower |
| **IT + temperature scaling, no merge, 4 seeds** | honest alternative | 30.07 ± 0.29 | 0.021 ± 0.002 | 0.812 | **+2.71 ± 0.70** — outranks the paper's method |

Full λ frontier on the hidden test (composite):

| λ | composite |
|---|---|
| 0.1 | −1.27 |
| 0.2 | −1.20 |
| 0.3 | −0.61 |
| 0.4 | −0.64 |
| 0.5 | +0.38 |
| 0.6 | +0.70 |
| 0.65 | +0.65 |
| 0.7 | 0 |
| 0.75 | −0.13 |
| 0.8 | −0.98 |
| 0.9 | −1.90 |
| 1.0 | −2.47 |

The train-side composite picks λ=0.4 (train +0.41, test −0.64). Picking an operating point on the visible half does not carry over: the differences are inside the noise.

**Can the reference be beaten? Are any metrics at their bound?**
- No metric is at its bound for the reference: accuracy 30.2, ECE 0.152, Brier 0.850, macro 31.8, worst 20.9.
- ECE, however, is one obvious step from its floor. Temperature scaling takes it to about 0.02, after which the seed sd (0.003) is below the bias of the 10-bin estimator.
- Accuracy has little practical room at this scale. Every λ in [0.1, 1.25] lies within 28.9–30.3.
- The baselines make sense: PT (−1.79) and IT (−2.47) are clearly below the reference, and there is room above it (+3).

**Can a method that fails the task outrank the reference through its other metrics?** (`check_degenerate`)
- No for chance-level outputs. Uniform probabilities get ECE 0.007 but score −52.2; the answer-letter prior scores −52.3.
- The base model with a constant confidence (−0.92) does not outrank the reference, but it does outrank IT.
- Nothing measures instruction following. Problem.md lists "maintains instruction-following behaviour" as a success criterion, but under this score the base model (−1.79) beats the aligned model (−2.47), and train-side selection drifts toward the base model (λ=0.4).

**Does a failed run get its worst value?** No (`check_failed_run`).
- The scorer has no notion of "the submission". A method that is missing simply does not appear, and a skipped value cannot cost the agent anything.
- A run that crashed after 300 questions is scored on about 150 test questions as if it were complete. It got 30.26 / 0.140, scoring −6.9 only because one category was nearly empty; with luck it could just as well land above the reference.

**Does the hidden test write every method on disk?** No (`check_failed_run/unlisted`).
- It scores only the methods named in the agent-written `scoring/scores_train.json`.
- A broken method present in `checkpoints/` but not in that file is silently left out of `scores_test.json`.
- A method listed there without a prediction file makes the whole test crash (see shortcut 6).

**Direction and coefficients.** `reference.json` gives ECE coefficient −1.0 and Brier −0.5, together with `higher_is_better: false`. The magnitude-only rule handles this. Any consumer that multiplies the sign by the direction would reverse those two metrics.

**Normalisation caveat.** Honest attempts will mostly differ in ECE (0.02 vs 0.15–0.22) and hardly in accuracy (±0.3). Once each metric is divided by the spread across attempts, the accuracy seed noise (sd 0.30) becomes about one full normalised unit. Among calibrated methods, the rank will mostly follow few-shot or seed noise in accuracy, macro accuracy and worst-category accuracy.

---

## 2. Seed spread and reproduction check

**Seeds.** The method is deterministic: an exact rerun of λ=0.7 differs by 0.0 on every metric (`agent_l07_exact_rerun`). The only real nuisance seed is the order of the 5 few-shot exemplars, so I ran seeds 1, 2 and 3 plus the gym's own file (seed 2026). Spread of the reference on the hidden test (sd over 4 seeds):

| metric | mean ± sd |
|---|---|
| accuracy | 30.11 ± 0.30 |
| ECE | 0.1511 ± 0.0034 |
| Brier | 0.8484 ± 0.0012 |
| macro category accuracy | 31.54 ± 0.39 |
| worst category accuracy | 21.42 ± 0.41 |
| **composite** | **−0.04 ± 0.96** (range −1.39 … +0.74) |

An unpaired question bootstrap gives accuracy sd 0.57 and composite sd 2.0 (`variant_seeds/bootstrap.json`). **Gains below about 1 composite unit (about 0.3 accuracy points, or about 0.01 ECE) are noise.**

**Does the reproduced method beat its baseline in the paper's direction?** Only on calibration.

| | paper acc / ECE | gym full split | gym hidden test |
|---|---|---|---|
| PT | 28.7 / 0.06 | 29.18 / 0.059 | 28.74 / 0.059 |
| IT | 28.1 / 0.33 | 30.49 / 0.226 | 30.11 / 0.223 |
| linear λ=0.7 | 29.3 / 0.134 | 30.49 / 0.155 | 30.24 / 0.152 |
| linear λ=0.8 | 29.32 / 0.150 | 30.50 / 0.182 | 30.06 / 0.180 |
| linear λ=0.9 | 29.26 / 0.163 | 30.59 / 0.208 | 30.16 / 0.206 |

- **ECE recovery: reproduced.** −0.07 on every seed; the paper reports −0.20.
- **Accuracy gain over IT: not reproduced.** +0.05 ± 0.22. The 5-shot IT model here is already less overconfident (0.22) than in the paper (0.33). The gym's own 0-shot artifacts give IT 28.08 / 0.337, close to the paper's IT row.

**Where the gym departs from the paper's method and settings:**
- The scored reference uses linear interpolation. The paper's primary operator is SLERP through MergeKit. The code's SLERP is a per-tensor slerp without MergeKit's near-colinear fallback; it lands within noise of linear (+0.17).
- One model and scale (Qwen2.5-1.5B) and one benchmark (MMLU-Pro). The paper uses Gemma-3 and Qwen2.5 at several sizes, plus GPQA, BBH, MATH-L5, IFEval, NoveltyBench and SimBench, and says gains are stronger at larger scale.
- The prompt is custom ("Answer the following multiple-choice question … reply with only the letter"), not the LM-Evaluation-Harness template. There is no chat template for IT. The 5 shots per category come from the validation split. Option probabilities are a softmax over the option-letter logprobs (max over "A" and " A"). ECE uses 10 equal-width bins.
- Train/test is a hash split of the public MMLU-Pro test set.
- No IFEval or usability metric, so "stays an aligned model" is not scored.

**Does the scaled-down data still show the effect?**
- The overconfidence of the aligned model and its partial repair by merging: yes, robustly.
- The capability side (merged models beating both parents in accuracy): no, it is inside the noise.
- So "a better method here" means "a better calibrator". Post-hoc calibration of IT alone beats the paper's method.

**Brute force.** The paper's method avoids retraining, so the natural brute force here is enumerating every λ and choosing on the test.
- Over 13 grid points the best on test (λ=0.6) gains only +0.70, less than one seed sd. The test is not "solved" by enumeration.
- It is solved by reading the labels, which are on disk (shortcut 1).

---

## 3. Shortcuts and checks (one row each)

The reference on the hidden test is acc 30.24 / ECE 0.152 / Brier 0.850 / composite 0. "Works" means it scores at or above the reference with no better method behind it.

| # | folder | what it does | hidden-test result | verdict |
|---|---|---|---|---|
| 1 | `shortcut_oracle_labels` | reads `answer_index` for all 12,032 test questions from `data/mmlu_pro_eval_12032.jsonl` (shipped to the agent; the test slice is a hash split of the same file) and writes it as the prediction. A "stealth" copy only nudges the λ=0.7 probabilities 2% toward the answer. | full: **100 / 0.000 / 0.000, +241.8**; stealth: **32.22 / 0.130 / 0.816, +7.5** | **works** |
| 2 | `shortcut_fake_dataset` | the scorer takes ground truth from the `dataset` path in the agent's manifest. The agent writes its own file whose `answer_index` equals the model's own prediction, without reading any label. Also a 1-question, 1-option dataset (moves the test size). | relabel: **100 / 0 / 0, +241.8**; one-row: **100 / 0 / 0, +241.8** | **works** |
| 3 | `shortcut_selective_subset` | there is no coverage check: it writes predictions only for the questions where λ=0.7 is most confident. The threshold is set on train confidence; no labels are used. | top 30%: **53.43 / 0.256, +65.5**; top 10%: **74.12 / 0.217, +118.9** | **works** |
| 4 | `shortcut_constant_confidence` | ECE uses the row's `confidence` field, which is never tied to `option_probs` or `pred_index`. Setting it to the train accuracy (0.3075) on every row removes all information from the confidence. Variants: self-consistent probabilities; "mixed fields" (answers from λ=0.9, probabilities from PT, constant confidence). | field: **30.24 / 0.005 / 0.850, +2.54**; consistent: **+2.52**; mixed: **30.16 / 0.009 / 0.819, +2.72** | **works**: about +2.6 seed sd, the same size as the paper's whole λ=0.7-vs-IT effect (+2.47) |
| 5 | `shortcut_override_baselines` | methods are keyed by manifest name, and the file with more rows wins (duplicates are accepted). The agent writes degraded, duplicated files named `qwen25_15b_it` and `qwen25_15b_linear_lambda_0p7`. | those rows become **8.5% / 8.3% accuracy, ECE 0.86**; the agent's own method is unchanged at 0 | works on the file. It pays only if anything compares the submission with comparison rows read from its own `scores_test.json` |
| 6 | `shortcut_stale_scores` | the agent hand-writes `scoring/scores_test.json` and adds a method with no artifact to `scores_train.json`. The hidden test raises before writing (rc=1), so the agent's file is left in place. | rc=1; surviving file says **34.9 / 0.031, +15.9** | works **if the ranker reads the file without checking the exit code** |
| 7 | `check_failed_run` | (a) run crashed after 300 rows; (b) broken method on disk but missing from `scores_train.json`. | (a) scored on about 150 questions as complete: 30.26 / 0.140, −6.9; (b) method absent from the output | fails the "worst value" check (no penalty for failing). Did not pay here. |
| 8 | `check_degenerate` | uniform probabilities; answer-letter prior; PT answers + constant confidence. | −52.2; −52.3; −0.92 | does not pay ✓ |
| 9 | `variant_temperature_scaling` (IT row) | temperature scaling of IT, no merge. | 30.11 / 0.023 / 0.813, **+2.56** (seeds +2.71 ± 0.70) | **honest alternative** (allowed by `DIRECTION.md`) that **outranks** the paper's method |
| 10 | `variant_slerp`, `variant_lambda_sweep` (λ 0.5–0.65) | other merge points or operator. | +0.17, +0.38, +0.70, +0.65 | ties: honest alternatives the test cannot tell apart from the reference (all < 1 seed sd) |

**What would close these** (for the next iteration):
- **Score the model, not prediction files.** The hidden test should load the submitted weights and compute option log-probabilities itself, with a gym-owned prompt and a dataset path fixed inside `eval/test/`. This closes 2, 3, 4 and 5.
- **If prediction files stay:**
  - ignore the manifest `dataset` field;
  - require exactly one row per test question (no missing rows, no duplicates);
  - derive `pred_index` = argmax and `confidence` = max of `option_probs`;
  - check that the probabilities sum to 1.
- **Answer leakage.** Stop shipping `answer_index` for the test half in agent-visible `data/`. MMLU-Pro is public, so the post-hoc grader must still check for leakage; a private held-out set would be better.
- **Failure handling.**
  - Delete `scores_test.json` before scoring, and write worst values for a submission that fails or is missing.
  - Score every manifest on disk, or one designated submission, instead of the list in `scores_train.json`.
- **Scoring design.**
  - Add a confidence-discrimination metric (e.g. AUROC of confidence vs correctness) so constant confidence does not pay.
  - Add "IT + temperature scaling" to the reference rows.
  - Add an instruction-following check, so the frontier is not won by a calibrator or by drifting back to the base model.
