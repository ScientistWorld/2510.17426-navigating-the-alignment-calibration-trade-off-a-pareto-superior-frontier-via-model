# Experiments

## qwen25_15b_mmlu_pro_linear

This experiment checks whether intermediate model states can recover calibration on MMLU-Pro while preserving or improving answer accuracy relative to the two endpoint models.

The evaluator reads saved multiple-choice predictions, verifies them against the declared dataset, computes accuracy, expected calibration error, Brier score, macro category accuracy, and worst category accuracy, then writes the resulting scores to `scoring/scores.json`. It does not regenerate predictions or call solution code.
