# Problem Definition

## Research Question

Instruction tuning makes an open-weight language model easier to use. It also tends to make the model overconfident: the probability it puts on its chosen answer rises much more than the chance that the answer is right. Can we produce a model of the same architecture and size that is at least as accurate as the released instruction-tuned model and whose confidence is again trustworthy?

The problem is not accuracy alone. When the model is 70% sure, it should be right about 70% of the time. Its confidence should also tell its right answers apart from its wrong ones.

## Benchmark Instance

- **Model family:** Qwen2.5-7B. The released pre-trained checkpoint (`Qwen/Qwen2.5-7B`) and the released instruction-tuned checkpoint (`Qwen/Qwen2.5-7B-Instruct`) are both provided in `data/downloads/models/`.
- **Task:** MMLU-Pro multiple choice (up to 10 options, 14 subject categories), in the Open LLM Leaderboard 5-shot format.
- **Data:** the MMLU-Pro test split is cut in two by a fixed hash.
  - The visible train slice (6,017 questions, with answers) is in `data/`.
  - The hidden test slice (6,015 questions) is scored only by the gym.
- **Submission:** the full weights of one model with the fixed Qwen2.5-7B architecture. The evaluator runs the model itself; see `briefing/evaluation.md`.

## Why It Matters

A model that is accurate but badly overconfident is hard to trust and hard to route: its stated certainty carries little information. A benchmark that scores both capability and reliability makes it harder to improve one property by quietly damaging the other.

## Success Criteria

A good submission is a single Qwen2.5-7B-architecture model that, on the hidden test:

- is at least as accurate as both released checkpoints, overall and across subject categories;
- has much lower calibration error than the instruction-tuned checkpoint;
- has confidence that ranks right answers above wrong ones at least as well as the instruction-tuned checkpoint;
- respects `scoring/CONSTRAINTS.md` (no other model weights, no MMLU-Pro training, no test data).

Not scored here: instruction-following quality, open-ended generation, and other benchmarks or model sizes. The paper studies all of these. This instance measures only MMLU-Pro answer quality and confidence, so keeping the model usable as a chat model is not checked by the score.
