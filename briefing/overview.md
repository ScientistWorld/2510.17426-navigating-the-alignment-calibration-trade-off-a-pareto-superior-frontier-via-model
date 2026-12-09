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
