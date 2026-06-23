# Evaluation

## Metrics

The benchmark has benefit metrics and constraint metrics.

Benefit metrics:

- **Accuracy**: task-level accuracy for multiple-choice and exact-answer benchmarks. Higher is better.
- **Strict instruction-following accuracy**: the fraction of IFEval prompts where all verifiable instructions are satisfied under the strict scoring mode. Higher is better.
- **Generation utility**: quality-oriented score for open-ended generation benchmarks when included. Higher is better.
- **Distributional prediction score**: task score for human-behavior simulation benchmarks when included. Higher is better.

Constraint metrics:

- **Expected Calibration Error (ECE)**: confidence calibration error on answerable benchmark items. Lower is better. ECE should be computed from the model's answer confidence and correctness using the same binning convention across all submitted systems.
- **Mean prediction confidence**: average confidence assigned to selected answers. This is diagnostic rather than a standalone objective; strong results should not come from confidence inflation disconnected from accuracy.
- **Diversity or distinctness**: output diversity on open-ended generation when included. Higher is better, and it guards against improvements that collapse output variety.
- **Resource parity**: model family, parameter scale, benchmark data, and evaluation protocol must remain fixed according to `scoring/CONSTRAINTS.md`.

## Baselines and Targets

Primary comparisons are against the released pre-alignment base model and its aligned instruction-tuned counterpart for the same architecture and scale. The base model is typically better calibrated but less instruction-following; the aligned model is the main usability baseline but often has much worse ECE.

The headline target is Pareto improvement over the aligned baseline: higher task accuracy with lower ECE on the same benchmark. The paper reports this effect across Gemma-3 and Qwen2.5 model families, including MMLU-Pro, GPQA, BBH, MATH Level 5, and IFEval. Reported calibration degradation from instruction tuning is large on MMLU-Pro: for example, Gemma-3-12B changes from 42.4% accuracy and 0.02 ECE in the base model to 39.8% accuracy and 0.53 ECE in the aligned model, while Qwen2.5-7B changes from 43.6% accuracy and 0.06 ECE to 43.1% accuracy and 0.45 ECE. Good submissions should recover a meaningful portion of this calibration loss without losing the aligned model's capability and interface benefits.

Secondary targets include robustness across model sizes, consistency across multiple benchmark families, and preservation of generative diversity or distributional prediction quality when those optional evaluations are run.

## Evaluation Protocol

Use the same model family, scale, tokenizer, precision, and prompting format for all compared systems. For aligned-chat models, apply the same chat template during evaluation whenever the baseline uses one. For base-model comparisons, use the benchmark's standard completion format.

Run benchmark inference in BF16 where supported. Follow the Open LLM Leaderboard evaluation settings used by the paper: MMLU-Pro 5-shot, GPQA 0-shot, BBH 3-shot, MATH Level 5 4-shot, and IFEval 0-shot strict scoring. Do not use accuracy normalization when computing calibration because raw answer probabilities are required for ECE.

For multiple-choice tasks, record both the selected answer and the probability or normalized confidence assigned to that answer. Compute accuracy and ECE from the same evaluated examples. Report results per dataset and aggregate only after per-dataset metrics are available.

Use deterministic decoding for scored answer extraction unless the benchmark explicitly requires sampling. For generation-diversity evaluations, fix sampling parameters and random seeds across all systems.

Do not tune on the test examples. Any search over candidate systems must use held-out development subsets or a predetermined validation split, and the final reported scores must come from a single locked evaluation run.
