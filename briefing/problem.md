# Problem Definition

## Research Question

How can an open-weight language model be improved after alignment so that it is both capable and reliable? The benchmark asks whether a candidate system can improve task performance on challenging reasoning and instruction-following evaluations while avoiding the common failure mode where aligned models become overconfident and poorly calibrated.

The problem is not just to maximize accuracy. A successful system must preserve or recover probabilistic reliability: when the model assigns high confidence to an answer, that confidence should correspond to the observed chance of being correct. The evaluation therefore treats calibration as a first-class constraint alongside benchmark accuracy.

## Why It Matters

Instruction tuning and other alignment procedures can make models easier to use, but they can also change the model's uncertainty estimates and output distribution. Systems that are accurate but severely overconfident are harder to trust, harder to route, and less useful in decision settings where uncertainty matters. A benchmark that scores both capability and calibration makes it harder to improve one property by silently damaging the other.

## Success Criteria

A successful submission produces a model variant for the fixed open-weight model family that:

- Improves or matches the aligned model's accuracy on knowledge, reasoning, math, and instruction-following tasks.
- Reduces calibration error relative to the aligned model on multiple-choice and exact-answer tasks.
- Maintains instruction-following behavior rather than reverting to a less usable base-model interface.
- Shows that the capability and calibration gains are not isolated to one dataset or one model scale.
- Does not rely on larger models, extra benchmark training data, test-set leakage, or evaluation-specific prompting shortcuts.
