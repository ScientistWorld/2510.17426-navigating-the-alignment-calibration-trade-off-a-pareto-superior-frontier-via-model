# Research Direction

## Research Problem

This benchmark is about improving the post-alignment capability-calibration trade-off of open-weight language models. The central question is whether a scientist can produce a model variant that performs well on challenging language-model evaluations while remaining calibrated and usable as an aligned instruction-following system.

## Core Contribution Area

The scientist must work on post-alignment model adaptation for a fixed base/aligned checkpoint family. Improvements should target the relationship between task capability, instruction-following behavior, and probabilistic reliability. A valid contribution should make the final model better positioned on this trade-off frontier, not merely raise one metric while ignoring calibration or usability.

## Approach Scope

In-bounds work includes methods that modify, regularize, select, or calibrate the fixed model artifacts under the constraints in `scoring/CONSTRAINTS.md`. The scientist may change the adaptation procedure, selection criterion, calibration strategy, validation protocol, or lightweight inference-time post-processing, provided the final system remains a single fixed-scale model evaluation and uses the same benchmark protocol.

Methods may use development subsets to choose hyperparameters or operating points. They may introduce new diagnostics for selecting reliable model variants as long as those diagnostics are not computed from held-out test labels.

## Out of Bounds

- Switching the task to pure accuracy maximization without calibration constraints.
- Replacing the fixed checkpoint family with a larger or unrelated model.
- Using a separate verifier, judge, or router model at inference time to improve benchmark answers.
- Training on or selecting candidate systems with held-out test examples.
- Changing benchmark prompts, shot counts, answer extraction, or scoring rules to favor the submitted system.
- Reporting only benefit metrics while omitting the reliability metrics that define the paper's main trade-off.
