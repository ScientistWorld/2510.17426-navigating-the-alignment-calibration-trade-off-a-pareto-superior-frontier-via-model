# Experiments

## qwen25_15b_mmlu_pro_linear

This experiment checks whether an intermediate model state can recover calibration on MMLU-Pro while preserving or improving answer accuracy relative to the two endpoint models.

The evaluator reads saved multiple-choice predictions, computes accuracy and expected calibration error, and writes the resulting scores to `scoring/scores.json`. It does not regenerate predictions or call solution code.
