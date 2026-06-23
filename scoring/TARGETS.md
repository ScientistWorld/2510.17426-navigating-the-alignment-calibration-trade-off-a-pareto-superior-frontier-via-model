# Scoring Targets

## qwen25_15b_mmlu_pro_linear

Evaluate multiple-choice answer quality and calibration on MMLU-Pro using the same Qwen2.5-1.5B parent pair and the reported intermediate linear interpolation settings.

Metrics:

- `accuracy`: percentage of questions answered correctly; higher is better.
- `ece`: expected calibration error over 10 confidence bins; lower is better.

The target is to improve answer accuracy without losing calibration quality. A valid improvement must report both metrics for endpoint baselines and each submitted merge coefficient.
