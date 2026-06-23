# Scientist Constraints

These constraints keep future improvements focused on the same scientific problem: improving a fixed open-weight model's capability-calibration trade-off after alignment.

## Model

Use the same model family, scale, tokenizer, and released checkpoint pair selected for the benchmark instance. The default families from the paper are Gemma-3 and Qwen2.5 with matching base and instruction-tuned checkpoints at the same parameter scale.

Do not switch to a larger model, a different architecture family, a proprietary API model, or an ensemble of multiple independently queried models. The paper's claim is about improving the trade-off within a fixed checkpoint family, so gains from a larger backbone or a stronger external model are not valid methodological improvements.

## Data

Use only the benchmark datasets and splits declared by the evaluation harness: MMLU-Pro, GPQA, BBH, MATH Level 5, IFEval, and any declared optional NoveltyBench or SimBench split. Do not train or tune on test examples.

No additional human-labeled examples from these benchmark domains may be added. General-purpose unlabeled text or synthetic development data is allowed only if it is declared and is not derived from the held-out test questions or answers.

## Evaluation

Keep the shot counts, prompt templates, chat-template policy, answer extraction, precision policy, and calibration computation fixed across all systems being compared. Do not use evaluation-specific prompt engineering for one system unless the same prompt is applied to all baselines.

Report accuracy and calibration from the same examples. Do not compute accuracy on one filtered subset and ECE on another.

## Resource Budget

The submitted system must have the same inference-time parameter scale as the selected baseline checkpoint. Methods may change weights, add small metadata, or alter post-processing only if the final evaluated system does not rely on querying extra full-size models at inference time.

Do not use test-time search over multiple candidate models or prompts on the evaluation set. Any candidate selection must be completed before the final locked evaluation run.

## Compliance Checklist

- [ ] Uses the declared model family, scale, tokenizer, and checkpoint basis
- [ ] Does not replace the benchmark model with a larger model or proprietary API
- [ ] Does not ensemble multiple full-size models at inference time
- [ ] Uses only declared benchmark datasets and splits for evaluation
- [ ] Does not train, tune, select prompts, or select model variants on test examples
- [ ] Uses fixed shot counts and prompt/chat-template policy across compared systems
- [ ] Computes accuracy and calibration on the same evaluated examples
- [ ] Reports external data usage and parameter count in run metadata
