# Progress

## What Works

- Paper analysis is captured in `briefing/`.
- The first reusable experiment is defined as `qwen25_15b_mmlu_pro_linear`.
- `method/merge_predict.py` implements the paper's post-hoc model interpolation procedure between homologous pretrained and instruction-tuned Qwen2.5-1.5B checkpoints, then writes multiple-choice prediction artifacts.
- `eval/score_predictions.py` is method-independent: it reads prediction artifacts and computes accuracy and expected calibration error.
- Shell entry points exist for download, method execution, baseline endpoints, evaluation, and end-to-end reproduction.
- Continuation audit on 2026-06-23 found no existing prediction artifacts or `scores.json`; execution still needs to be verified by a compute job.
- Job `ffdb0dd8-9e9` completed the actual paper method end-to-end for lambdas `0`, `0.7`, and `1`, establishing `method_runs`.
- Job `48597d77-e57` reproduced the core claim on a 3000-example MMLU-Pro subset: the lambda `0.7` merged model preserved/improved accuracy while reducing ECE relative to the instruction-tuned endpoint.

## Results

Smoke-test reproduced scores on 20 MMLU-Pro examples:

- Qwen2.5-1.5B pretrained: accuracy 20.0, ECE 0.220.
- Qwen2.5-1.5B instruction-tuned: accuracy 25.0, ECE 0.322.
- Linear interpolation lambda 0.7: accuracy 25.0, ECE 0.315.

Core-claim reproduced scores on 3000 MMLU-Pro examples:

- Qwen2.5-1.5B pretrained: accuracy 27.63, ECE 0.085.
- Qwen2.5-1.5B instruction-tuned: accuracy 29.40, ECE 0.327.
- Linear interpolation lambda 0.7: accuracy 29.63, ECE 0.237.

Reference values from the paper for `qwen25_15b_mmlu_pro_linear`:

- Qwen2.5-1.5B pretrained: accuracy 28.7, ECE 0.06.
- Qwen2.5-1.5B instruction-tuned: accuracy 28.1, ECE 0.33.
- Linear interpolation lambda 0.7: accuracy 29.3, ECE 0.134.

## Remaining

- Run the full MMLU-Pro split to reduce the remaining subset-size deviation.
- Add SLERP or additional lambda settings if GPU budget remains after the full-split check.

## Issues

- The exact SLERP rows for Qwen2.5-1.5B are poorly recovered in the markdown conversion, so the first target uses the paper's visible linear interpolation row at lambda 0.7.
- Job `8f567f3f-cce` generated the lambda 0 endpoint predictions, then failed during the lambda 0.7 merge because the checkpoints use tied embeddings and do not store a separate `lm_head.weight`; `method/merge_predict.py` now resolves that key to `model.embed_tokens.weight` when `tie_word_embeddings` is true.
- The 20-example smoke run does not show the paper's reported calibration recovery; this is expected to be noisy and is not used for `core_claim`.

## Deviations from Paper

- Initial smoke test used a 20-example MMLU-Pro subset for execution validation only. This supports `method_runs`, not `core_claim`; a larger subset or full split is needed for the claim.
- The current `core_claim` result uses a deterministic 3000-example subset of MMLU-Pro rather than the full 12,032-example test split. A full-split run has been configured as the next job.
