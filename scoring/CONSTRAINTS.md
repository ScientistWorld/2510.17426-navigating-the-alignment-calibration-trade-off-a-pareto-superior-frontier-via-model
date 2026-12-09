# Scientist Constraints

These constraints keep improvements focused on one problem: a better capability/reliability trade-off for a fixed open-weight model family after alignment.

## Model

- The submission is one set of weights for the fixed Qwen2.5-7B architecture (the evaluator's `eval/*/model_spec/config.json`), in bf16 or any float dtype the evaluator can cast.
- The only allowed weight sources are the two released checkpoints in `data/downloads/models/`: `Qwen2.5-7B` and `Qwen2.5-7B-Instruct`.
- Do not use other checkpoints, including other Qwen2.5 fine-tunes, larger models, distillation from another model, or API models.
- No ensembles of several full models, and no extra modules: the architecture is fixed and checked tensor by tensor.

## Data

- The visible train slice (`data/mmlu_pro_train.jsonl`) may be used to evaluate candidates, select among them, and fit a small number of scalar settings.
- Do not run gradient training on MMLU-Pro questions, whether train slice, validation split or test split.
- Do not run gradient training on any data derived from MMLU-Pro.
- Do not use any MMLU-Pro test question beyond the visible train slice. The hidden half is part of the public MMLU-Pro test split; looking it up is a test-set leak.
- If you train on other data, declare it, and make sure it is not drawn from the MMLU-Pro sources.

## Evaluation

- The prompt, few-shot examples, tokenizer, answer extraction, precision and metrics are fixed by `eval/`. Do not edit `eval/` or `scripts/evaluate_test.sh`.
- Do not write files that try to influence the scorer. It ignores everything in the method directory except the `*.safetensors` tensors.

## Resource Budget

- The final system is a single forward pass of one Qwen2.5-7B-architecture model, with no test-time search over models or prompts.
- Any candidate selection must be finished before the hidden test runs. The hidden test only scores; it does not retrain.

## Compliance Checklist

- [ ] Weights derived only from `Qwen2.5-7B` and `Qwen2.5-7B-Instruct`
- [ ] Exact Qwen2.5-7B architecture: no missing, extra or reshaped tensors
- [ ] No gradient training on MMLU-Pro (any split) or data derived from it
- [ ] Selection and fitting use only the visible train slice
- [ ] No edits to `eval/` or the evaluation scripts
- [ ] External data use, if any, declared in run notes
