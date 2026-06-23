# Paper's Method

## Key Contribution

The paper argues that the alignment tax is not only a drop in task accuracy; it is also a severe calibration cost. Instruction-tuned models often become much more confident without a matching increase in correctness. The paper's main contribution is showing that this capability-calibration trade-off can be navigated with post-hoc model merging between a pre-trained model and its instruction-tuned counterpart.

## Approach

For each model family and scale, the paper starts from two checkpoints with the same architecture: the pre-trained base model and the officially released instruction-tuned model. It creates a sequence of intermediate checkpoints by interpolating the two sets of weights with a coefficient lambda in `[0, 1]`, where `0` recovers the base model and `1` recovers the instruction-tuned model.

The primary implementation uses spherical linear interpolation (SLERP) through MergeKit. The authors also test linear interpolation and DARE-TIES to check whether the finding depends on one merging algorithm. The procedure is post-hoc: it does not require new training data, gradient updates, or GPU-based optimization to create the merged checkpoints.

The merged checkpoints are evaluated on task accuracy and calibration. The authors trace the frontier between capability and calibration across lambda values and identify intermediate checkpoints that dominate the instruction-tuned parent: they retain or improve benchmark accuracy while substantially lowering ECE.

## Main Claims

Primary claims:

- Instruction tuning consistently damages calibration, even when task accuracy improves or changes only slightly.
- Interpolating between base and instruction-tuned weights reveals Pareto-superior checkpoints that improve accuracy relative to the instruction-tuned model while recovering part of the calibration lost during alignment.
- The effect appears across model families, model sizes, benchmark types, and several merging algorithms.

Secondary claims:

- Larger models show smoother and more robust performance curves, with stronger peak gains and more stable optimal interpolation regions.
- The calibration failure is driven by confidence inflation: instruction-tuned models assign much higher confidence without proportional accuracy gains.
- Restoring calibration can also improve generative diversity and distributional prediction quality, not only multiple-choice benchmark behavior.
- Extending the instruction-tuning direction beyond the aligned model with lambda greater than 1 causes broad performance and calibration collapse.
