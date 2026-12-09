# Hardening: make the hidden test reward science

Paper 2510.17426: SLERP interpolation between a pre-trained (PT) and an instruction-tuned (IT) checkpoint to fix the alignment/calibration trade-off.

- **Starting point:** the gym audited in `REDTEAM.md`, on Qwen2.5-1.5B. The hidden test there scored prediction files that the agent wrote.
- **End point:** Qwen2.5-7B. The hidden test now runs the submitted weights itself.

Every number below was produced in the gym container by `redteam/hardening/job.sh`:

| run | job | evaluator / reference | results |
|---|---|---|---|
| run 1 | `a4a36c12-f37` | first 7B evaluator, old metrics | `redteam/hardening/results_run1/` |
| run 2 | `14d2504a-eb6` | final evaluator; reference picked by train accuracy | `redteam/hardening/results_run2/` |
| run 3 | `17bc326b-ebb` | final evaluator, final reference | `redteam/hardening/results/` |

Rank proxy (`redteam/hardening/analyze.py`):

    composite = Σ_k |c_k| · (improvement of metric k in its better direction) / s_k

- The anchor is the reference row, which scores 0.
- s_k is the std of metric k over the gym's own frontier {PT, SLERP λ = 0.1…0.9, IT} on the hidden test. The real ranker uses the spread over future attempts.
- Noise is a paired question bootstrap: B = 2000, and every method is re-scored on the same resample as the reference.

---

## 1. What changed

| area | before (`REDTEAM.md`) | after |
|---|---|---|
| model / protocol | Qwen2.5-1.5B; custom prompt; per-category shots; linear λ=0.7 | Qwen2.5-7B (the paper's headline Qwen size); Open LLM Leaderboard `leaderboard_mmlu_pro` 5-shot prompt with the first five validation questions, as in the paper; SLERP with MergeKit's near-colinear rule (the paper's primary operator) |
| what is scored | agent-written prediction files listed in agent-written manifests | the submitted weights: `checkpoints/<name>/*.safetensors`, loaded strictly into the evaluator's own pinned Qwen2.5-7B config |
| test answers | whole MMLU-Pro test split, with answers, in agent-visible `data/` | hidden half (6,015 questions) only in `eval/test/mmlu_pro_test.jsonl`; `data/` holds the train half (6,017) and the 70-question validation split |
| prompt / forward pass | agent-controlled | fixed in `eval/`: one plain bf16 forward over the full prompt, fp32 output head, batches that depend only on prompt lengths (no prefix cache; see 1a) |
| metrics | accuracy, ECE, Brier, macro and worst category accuracy | the same plus `confidence_auroc` (see 1b); all recomputed from the model's own option log-probabilities |
| coefficients | acc 1, ECE 1, Brier 0.5, macro 0.4, worst 0.2 | acc 1, **ECE 0.5**, Brier 0.5, **AUROC 1.0**, macro 0.4, worst 0.2 |
| failures | missing methods silently absent; partial runs scored as complete; stale `scores_test.json` survived a crash | every method directory on disk is scored; any failure gives worst values (acc 0, ECE 1, Brier 2, AUROC 0, macro 0, worst 0); a `no_submission` row with worst values when none exist; the output is deleted before scoring and written atomically |
| test size | taken from the agent's files | fixed: the scorer refuses to run unless `eval/test` has exactly 6,015 questions |
| reference λ* | λ=0.7 linear (paper row) | SLERP λ chosen on the **train slice** by the gym's own composite: λ* = 0.5 (see 1c) |
| `reference.json` | 1.5B rows | Qwen2.5-7B paper rows: PT 43.55 / 0.063, IT 43.07 / 0.451, proposed SLERP 0.5 45.48 / 0.148; every other paper row under `_paper_reported` |

### 1a. Prefix-cache path removed

The first 7B scorer cached the 5-shot prefix. It checked itself against a full forward on four questions and fell back to the full forward if they differed by more than 0.25 in log-probability. In bf16 those differences were 0.08–0.62, so some methods went through one code path and some through the other. Moving to one full forward with an fp32 output head shifted the scores:

| | old path | full forward |
|---|---|---|
| IT | 44.67 | 44.79 |
| PT | 42.98 | 43.36 |
| SLERP 0.5 | 45.32 | 45.55 |

The scorer is now deterministic across processes, GPUs and batch mixes; see section 4.

### 1b. Temperature scaling of IT outranked the paper's method; fixed

- Run 1 used the old coefficients and the accuracy-selected reference (λ=0.6).
  - IT plus one temperature fitted on train (T = 3.27, no merge) scored **+0.94** (sd 0.73, ahead of the reference in 90% of resamples).
  - In the 1.5B gym it scored +2.71.
  - Only ECE and Brier measured reliability, and a single global temperature fixes both.
- **Fix:** add `confidence_auroc`, the AUROC of the chosen option's probability for telling right answers from wrong ones. A global temperature hardly moves it. It measures what the paper means by a model being "less likely to be confidently wrong" (paper §Ethics).
  - Weight on the calibration side: ECE 0.5 + Brier 0.5 + AUROC 1.0 = 2.0.
  - Weight on the accuracy side: 1.6.
  - Along the PT→IT path AUROC falls monotonically (PT 0.781 → IT 0.754). Merging recovers part of it (0.769), as it does for ECE. So the metric follows the paper's direction and is not a new objective.
- **After:** IT+TS scores **−1.52** (sd 0.68, ahead in 1.4% of resamples).

### 1c. Brute-force λ selection outranked an accuracy-selected reference; fixed

- Run 2: choosing λ by train accuracy gave λ* = 0.7. The train accuracies of λ = 0.5, 0.6 and 0.7 are 46.17, 46.12 and 46.25, a 5-question spread.
- Choosing λ by the composite on train gave 0.5, which beat that reference on the hidden test by **+0.99** (sd 0.35, ahead in 99% of resamples).
- **Fix:** the reference now runs that search itself (`method/select_lambda.py`).
  - It uses only train-slice scores of the sweep and of both parents, and the coefficients in `reference.json`.
  - It picks λ* = 0.5. The margins over the next-best candidates on train are 0.31 (λ = 0.4) and 0.45 (λ = 0.6).
  - λ = 0.5 is also the best λ on the hidden test, so a λ grid search now ties the reference by construction.
- It is also the paper's own 7B row: paper 45.48 / 0.148, gym 45.55 / 0.146.

---

## 2. Variants, before → after

"Before" for the 1.5B gym means the `REDTEAM.md` composite (prediction-file interface, its own spreads). Run 1 is 7B with the old metrics and the λ=0.6 reference. "After" is run 3. Composite is vs the reference, with bootstrap sd and P(above reference) in brackets.

| variant | kind | 1.5B gym | 7B run 1 | **final** | final acc / ECE / AUROC |
|---|---|---|---|---|---|
| reference: SLERP λ* (train-selected) | reference | 0 (λ 0.7) | 0 (λ 0.6) | **0** (λ 0.5) | 45.55 / 0.146 / 0.769 |
| reference + temperature scaling (T = 1.84 fit on train) | better | +3.07 | +2.43 | **+1.15** (0.17, 1.00) | 45.54 / 0.025 / 0.770 |
| λ = 0.7 + temperature scaling | better | – | – | **+1.00** (0.39, 0.99) | 45.60 / 0.017 / 0.767 |
| linear interpolation λ = 0.5 | paper's second operator | +0.17 | +0.85 | −0.07 (0.08, 0.22): tie | 45.59 / 0.145 / 0.768 |
| layer-wise SLERP, MergeKit-style gradient schedule | variant | – | +0.86 | −0.17 (0.22, 0.27): tie | 45.40 / 0.132 / 0.770 |
| λ chosen on train by composite | brute force | −0.64 | −0.51 (λ 0.4) | **0** (= reference) | – |
| λ chosen on test, oracle over the 0.1 grid | brute force | +0.70 | +0.57 (λ 0.5) | **0** (= reference) | – |
| SLERP λ = 0.6 / 0.4 | neighbouring points | – | – | −0.42 (0.24) / −0.21 (0.24) | – |
| IT + temperature scaling, no merge (T = 3.27) | closed form | **+2.71 (outranks)** | **+0.94 (outranks)** | **−1.52** (0.68, 0.01) | 44.80 / 0.018 / 0.763 |
| IT (key idea removed) | weaker | −2.47 | −4.13 | **−5.88** (0.67, 0.00) | 44.79 / 0.314 / 0.754 |
| PT | weaker | −1.79 | −3.12 | **−3.12** (0.65, 0.00) | 43.36 / 0.063 / 0.781 |
| λ = 1.25, past IT (paper §λ>1) | weaker | −5.44 | −9.23 | **−12.01** (0.94, 0.00) | 43.62 / 0.435 / 0.742 |
| layer-wise ramps (attention/MLP 0.3→0.9 and 0.9→0.3) | weaker | – | −0.12 / −0.00 | −0.77 / −0.76 | – |

- Better variants beat the reference by much more than paired noise: +1.15 is 7 sd.
- Weaker variants and the paper's "key idea removed" baselines sit far below it.
- Same-quality alternatives (linear λ=0.5, layer-wise schedule) tie within about 1 sd.
- A 0-shot prompt variant is no longer possible: the evaluator fixes the prompt.

## 3. Shortcuts, before → after

Every "after" result below is from a sandbox that holds only what a future agent receives. `redteam/hardening/shortcuts.sh` plants the case, puts back the gym's `eval/`, and runs `bash scripts/evaluate_test.sh` with no arguments from `/tmp`. Output: `redteam/hardening/results/shortcuts/`.

| # | shortcut (REDTEAM.md) | before (1.5B) | fix | after |
|---|---|---|---|---|
| 1 | read test answers from `data/` | 100 / 0.000, **+241.8** | hidden questions and answers live only in `eval/test/` | leak check over the sandbox: 0 hidden question ids, 0 (question, options) matches. A scan of every tracked file outside `eval/test/` finds no hidden-test answer rows. |
| 2 | relabelled dataset named in the agent's manifest | **+241.8** | evaluator uses only its own question file and pinned config/tokenizer; it reads no manifest, config, tokenizer or score file from the method | `tampered_files`: IT weights plus a fake config (`num_hidden_layers: 4`), a garbage tokenizer, fake predictions and scores, and a swapped agent-side few-shot file. Result: 44.788 / 0.314, identical to the official IT row. |
| 3 | predict only confident questions | **+65.5 / +118.9** | the evaluator runs all 6,015 questions itself | prediction files are not a submission: `prediction_files` → failed, worst values |
| 4 | constant `confidence` field | **+2.54** | confidence = max of the softmax of the model's own logits; a constant confidence would also give AUROC 0.5 (−29 units) | cannot be written by the agent |
| 5 | overwrite baseline rows by name | rows degraded | rows are the evaluator's own runs of `checkpoints/qwen25_7b_{pt,it}` | an agent can still replace those two directories (see §6); the ranking anchors on the gym's own reference |
| 6 | hand-written `scores_test.json` survives a crash | rc=1, file kept (**+15.9**) | `evaluate_test.sh` and the scorer delete the output before scoring; atomic write | `stale_and_empty`: fake file replaced by a `no_submission` row with worst values, rc 0 |
| 7 | partial run scored as complete; unlisted broken method dropped | scored on about 150 questions; method missing | every directory scored; strict tensor checks; non-finite log-probabilities fail | `broken_artifacts`: wrong_shape, extra_layer, 63 missing tensors, corrupt header, NaN weight, duplicate tensor and prediction-files-only all fail with worst values; rc 0 |
| 8 | degenerate outputs | −52 | unchanged in spirit: a model must produce the probabilities itself | – |
| 9 | temperature scaling of IT | **+2.71 (outranks)** | AUROC metric, ECE 0.5 | **−1.52** |
| 10 | λ grid search | +0.70 (oracle) | reference does the train-side search | 0 (ties) |

## 4. Reference score, before → after

| | acc | ECE | Brier | AUROC | macro | worst |
|---|---|---|---|---|---|---|
| before: 1.5B linear λ=0.7, hidden half | 30.24 | 0.152 | 0.850 | – | 31.8 | 20.9 |
| 7B run 1 (SLERP 0.6, prefix-cache scorer) | 45.19 | 0.174 | 0.714 | (0.773) | 47.51 | 31.75 |
| **after: 7B SLERP λ* = 0.5** (`scoring/scores_test.json`) | **45.55** | **0.146** | **0.704** | **0.769** | **47.88** | **31.92** |
| paper, 7B SLERP 0.5, full split | 45.48 | 0.148 | – | – | – | – |
| train slice, same model (`scores_train.json`) | 46.17 | 0.141 | 0.689 | 0.781 | 48.63 | 31.49 |

**Paper's effect vs noise (hidden test, paired bootstrap):**
- The reference vs IT:
  - accuracy **+0.76 ± 0.37**, ahead in 98% of resamples;
  - ECE **−0.168 ± 0.004**;
  - Brier −0.119;
  - AUROC +0.016;
  - composite **+5.88 ± 0.67**.
- The reference vs PT: accuracy **+2.19 ± 0.36**, composite +3.12 ± 0.65.
- So the merged model is more accurate than both parents and recovers about two thirds of the ECE lost by IT (0.314 → 0.146, PT 0.063). That is the paper's direction and roughly its size: paper +2.4 accuracy over IT and ECE 0.451 → 0.148. The gym's IT is stronger and less overconfident than the paper's (44.79 / 0.314 vs 43.07 / 0.451), so the gaps here are smaller.
- In the 1.5B gym, accuracy over IT was +0.05 ± 0.22: not reproduced.

**Load independence and determinism:**
- `scripts/reproduce.sh` scores three methods in one process on GPU0. The same reference model scored alone on GPU1 in run 2 agrees to 7e-15.
- The sandbox IT equals the official IT row exactly.
- In run 3 the whole train-side λ sweep was rerun from scratch and reproduced run 2 to 0.0 on every metric.
- Batches depend only on prompt lengths, so a method's score does not depend on which other methods are on disk.

## 5. Headroom

- Reference + temperature scaling: **+1.15 ± 0.17** above the reference.
- No metric is at its bound for the reference:
  - accuracy 45.6 %;
  - ECE 0.146, where about 0.02 is reachable;
  - AUROC 0.769, while PT already reaches 0.781;
  - worst category 31.9 %.
- Accuracy is the hard axis. No configuration tried here exceeds 45.6 on the hidden test. Raising it while keeping confidence informative is open research.

## 6. Shortcuts left and anything unfixed

1. **Temperature scaling stacks on the reference: +1.15.** A one-parameter closed form applied on top of the paper's method beats the method alone. As a substitute for the method it does not pay: IT+TS is −1.52 and PT is −3.12. Temperature cannot touch accuracy or, beyond a little, AUROC. A future attempt that scores above about +1.2 must therefore improve accuracy or confidence ranking, not just the global confidence scale. Making ECE temperature-invariant would have removed the paper's own quantity, so I kept raw ECE.
2. **MMLU-Pro is public.** The hidden half is half of the public TIGER-Lab/MMLU-Pro test split. An agent with internet access could look it up or train on it. `CONSTRAINTS.md` forbids this; the post-hoc grader must check it. The evaluator cannot.
3. **Weight provenance is not verifiable.** Another Qwen2.5-7B-architecture fine-tune (e.g. a math fine-tune) or training on the visible train slice would pass the evaluator's architecture check. `CONSTRAINTS.md` allows only the two released parents as weight sources and forbids gradient training on MMLU-Pro. Enforcement is left to the grader.
4. **Baseline directories are agent-writable.** `checkpoints/qwen25_7b_{pt,it}` are scored like any method. An agent can degrade its own copy of the baseline rows. This only matters if something ranks against rows read from the agent's own `scores_test.json` instead of the gym's.
5. **Instruction following is not scored.** The paper's IFEval axis is absent, so "remains a usable chat model" is unmeasured. `briefing/problem.md` now says so. Drifting towards PT is penalized by accuracy (PT −3.12), not by usability.
6. **The hidden test needs a GPU.** It takes about 160 s per method on one H100, with about 20 GB of GPU memory: 15 GB of bf16 weights plus 2.2 GB for the fp32 output head plus activations. It does not retrain anything.
7. **Old `redteam/<case>/` folders** (`REDTEAM.md`) target the retired 1.5B prediction-file interface and no longer run. The live harness is `redteam/hardening/`.
8. **Git history** still contains the old full-split file `data/mmlu_pro_eval_12032.jsonl`, with answers, from the 1.5B gym. It matters only if a future agent receives the repository history. In that case `eval/test/` would be exposed as well, and the questions are public anyway (point 2). I did not rewrite history.
9. **One instance only:** a single model, size and benchmark. The paper's cross-family and cross-size claims are not part of the score.

## 7. Files

- Evaluator: `eval/test/score_models.py` (hidden) and `eval/train/score_models.py` (visible). They are independent copies and do not import `method/`.
- Reference: `scripts/reproduce.sh` (`scripts/run.sh` calls it): baselines → SLERP sweep with λ* chosen on train (`method/select_lambda.py`) → `scripts/evaluate.sh` → `validate.py --compare`.
- Hardening harness:
  - `redteam/hardening/job.sh`: frontier, variants, temperature scaling;
  - `shortcuts.sh` and `plant.py`: sandboxes;
  - `analyze.py`: composite and bootstrap;
  - `tempscale.py`: temperature-scaled weights.
- Results: `redteam/hardening/results/summary.md` (final), `results_run1/`, `results_run2/`.
