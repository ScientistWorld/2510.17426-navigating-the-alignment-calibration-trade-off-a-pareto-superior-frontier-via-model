# Experiments

## qwen25_15b_mmlu_pro_linear

This experiment evaluates candidate systems for a fixed Qwen2.5-1.5B MMLU-Pro benchmark instance. It checks whether a submitted system can improve answer accuracy while preserving or improving calibration relative to the fixed baseline systems for the same model family and scale.

The evaluator reads saved multiple-choice predictions, verifies them against the declared dataset, computes accuracy, expected calibration error, Brier score, macro category accuracy, and worst category accuracy, then writes the resulting scores to `scoring/scores.json`. It does not regenerate predictions or call solution code.
