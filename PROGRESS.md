# Progress

## Current State (2026-12-09)

- **Instance:** Qwen2.5-7B (PT) and Qwen2.5-7B-Instruct (IT) on MMLU-Pro, Open LLM Leaderboard 5-shot protocol. The MMLU-Pro test split is hash-split (seed `mmlu-pro-agent-gym-v1`) into:
  - a visible train slice of 6,017 questions (`data/`);
  - a hidden test slice of 6,015 questions (`eval/test/`).
- **Method (paper):** `method/merge.py` is SLERP following MergeKit's per-tensor rule, run with fp32 math and stored in bf16. `scripts/method.sh` does the rest:
  - sweeps λ = 0.1…0.9;
  - scores every merge and both parents on train;
  - picks λ* with `method/select_lambda.py` (the gym composite, train slice only), which gives λ* = 0.5;
  - writes `checkpoints/qwen25_7b_slerp_lambda_0p5/`.
- **Baselines:** `checkpoints/qwen25_7b_{pt,it}/` link the released shards.
- **Evaluation:**
  - `eval/train/score_models.py` and `eval/test/score_models.py` are independent copies. Each loads the submitted weights strictly into the pinned architecture and runs the fixed 5-shot prompt.
  - Metrics: accuracy, ECE, Brier, confidence AUROC, macro and worst category accuracy.
  - `scripts/evaluate_test.sh` takes no arguments and writes `scoring/scores_test.json`. `scripts/evaluate_train.sh` writes `scoring/scores_train.json`. `scoring/scores.json` mirrors the test scores.
- **Entry point:** `scripts/run.sh` → `scripts/reproduce.sh`, which needs 1 GPU and about 1 hour.

## Results (hidden test, 6,015 questions)

| model | acc | ECE | Brier | AUROC | macro | worst | paper (full split) acc / ECE |
|---|---|---|---|---|---|---|---|
| PT | 43.36 | 0.063 | 0.690 | 0.781 | 45.75 | 28.01 | 43.55 / 0.063 |
| IT | 44.79 | 0.314 | 0.822 | 0.754 | 47.03 | 30.39 | 43.07 / 0.451 |
| SLERP λ* = 0.5 (reference) | 45.55 | 0.146 | 0.704 | 0.769 | 47.88 | 31.92 | 45.48 / 0.148 |

The full frontier, the variants and the shortcut checks are in `HARDENING.md` and `redteam/hardening/results/summary.md`.

## Deviations from Paper

- The gym scores half of the MMLU-Pro test split, so differences of a few tenths are sampling noise.
- One model size (7B) and one benchmark. GPQA, BBH, MATH-L5, IFEval, NoveltyBench, SimBench, Gemma-3 and other sizes are not part of the gym.
- The IT checkpoint scored here is more accurate and less overconfident than the paper's IT row (44.79 / 0.314 vs 43.07 / 0.451), so the gains over IT are smaller than in the paper. They are still larger than paired noise.
- λ* is chosen on the visible train slice under the gym's composite; the paper reports the whole sweep. Selecting by train accuracy alone would give λ = 0.7. Its scores are within noise of λ = 0.5 on accuracy but have higher ECE: 45.54 / 0.195, paper 45.82 / 0.192.

## History

The earlier Qwen2.5-1.5B instance, which scored agent-written prediction files, is described in `REDTEAM.md` and in the older entries of `MILESTONES.md`. `HARDENING.md` gives the before/after numbers.
