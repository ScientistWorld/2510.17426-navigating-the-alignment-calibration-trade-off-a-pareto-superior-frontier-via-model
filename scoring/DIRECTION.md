# Research Direction

## Research Problem

Alignment (instruction tuning) of an open-weight model changes its accuracy only a little but makes it heavily overconfident. The question is how to obtain, from a released pre-trained/instruction-tuned checkpoint pair, one model that is both capable and reliable. Its answers should be at least as accurate as either checkpoint's, and its confidence should be well calibrated and informative.

## Core Contribution Area

Post-hoc construction of a model from a fixed pair of checkpoints, `Qwen2.5-7B` and `Qwen2.5-7B-Instruct`. A contribution moves the submitted model to a better place on the accuracy/reliability frontier measured by the gym. It should not raise one metric while damaging the others.

## Approach Scope

In bounds:
- Any way of producing one Qwen2.5-7B-architecture weight set from the two checkpoints.
- Selection criteria and validation protocols that use only the visible train slice.
- Fitting a few scalar settings on the visible train slice.
- Analysis of where in the network the reliability change happens.

Results must be reported on all six metrics.

## Out of Bounds

- Other model weights (larger models, other fine-tunes, API models, distillation from them).
- Gradient training on MMLU-Pro or data derived from it.
- Using any hidden-test question or answer, including looking up the public MMLU-Pro test split.
- Changing the evaluator, prompt, tokenizer, few-shot examples or metrics.
- Pure accuracy maximization that ignores the calibration, Brier and AUROC metrics.
