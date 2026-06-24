# Scoring Targets

## qwen25_15b_mmlu_pro_linear

Evaluate multiple-choice answer quality and calibration on MMLU-Pro for the fixed Qwen2.5-1.5B benchmark instance. Submitted systems must use the same model scale, tokenizer, data split, and prediction-artifact format so accuracy and calibration are comparable across candidate variants and fixed baselines.

Metrics:

- `accuracy`: percentage of questions answered correctly; higher is better.
- `ece`: expected calibration error over 10 confidence bins; lower is better.
- `brier_score`: multiclass Brier score over all answer-option probabilities; lower is better.
- `macro_category_accuracy`: unweighted mean accuracy across MMLU-Pro categories; higher is better.
- `worst_category_accuracy`: lowest per-category accuracy; higher is better.

The target is to improve answer accuracy without losing calibration quality. A valid improvement must report the headline accuracy/ECE pair plus the distributional and category-robustness metrics for the fixed baselines and each submitted candidate.
