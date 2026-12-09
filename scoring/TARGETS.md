# Scoring Targets

## qwen25_7b_mmlu_pro

One model with the fixed Qwen2.5-7B architecture, submitted as weights, is scored by the gym on the hidden half of the MMLU-Pro test split (6,015 questions) with a fixed 5-shot prompt. It is compared with the released pre-trained and instruction-tuned Qwen2.5-7B checkpoints and with the reference row in `scoring/reference.json`.

Metrics (all in `scoring/scores_test.json`; coefficients in `scoring/reference.json`):

- `accuracy`: % of questions answered correctly; higher is better. Benefit.
- `ece`: expected calibration error, 10 equal-width confidence bins; lower is better. Constraint: the paper's calibration metric.
- `brier_score`: multiclass Brier score over all option probabilities; lower is better. Constraint.
- `confidence_auroc`: AUROC of the selected option's probability as a detector of correct answers; higher is better. Constraint: does the confidence separate right from wrong answers?
- `macro_category_accuracy`: unweighted mean accuracy over the 14 MMLU-Pro categories; higher is better. Benefit.
- `worst_category_accuracy`: lowest per-category accuracy; higher is better. Constraint: no subject is sacrificed.

Target: a model that is more accurate than both released checkpoints while recovering most of the calibration lost by the instruction-tuned one. On the hidden test the instruction-tuned checkpoint has accuracy 44.79 and ECE 0.314; the pre-trained checkpoint has 43.36 and 0.063. The paper reports a 7B configuration at 45.48 / 0.148 on the full split.
