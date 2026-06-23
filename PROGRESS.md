# Progress

## What Works

- Paper analysis is captured in `briefing/`.
- The first reusable experiment is defined as `qwen25_15b_mmlu_pro_linear`.
- `method/merge_predict.py` implements the paper's post-hoc model interpolation procedure between homologous pretrained and instruction-tuned Qwen2.5-1.5B checkpoints, then writes multiple-choice prediction artifacts.
- `eval/score_predictions.py` is method-independent: it reads prediction artifacts and computes accuracy and expected calibration error.
- Shell entry points exist for download, method execution, baseline endpoints, evaluation, and end-to-end reproduction.
- Continuation audit on 2026-06-23 found no existing prediction artifacts or `scores.json`; execution still needs to be verified by a compute job.

## Results

No reproduced scores yet. The first submitted job is a small GPU smoke test on MMLU-Pro with lambda values `0`, `0.7`, and `1`.

Reference values from the paper for `qwen25_15b_mmlu_pro_linear`:

- Qwen2.5-1.5B pretrained: accuracy 28.7, ECE 0.06.
- Qwen2.5-1.5B instruction-tuned: accuracy 28.1, ECE 0.33.
- Linear interpolation lambda 0.7: accuracy 29.3, ECE 0.134.

## Remaining

- Run the smoke job and verify the method executes end-to-end.
- If the smoke job succeeds, scale the evaluation subset upward before claiming `core_claim`.
- Add SLERP or additional lambda settings if GPU budget remains after the core claim is supported.

## Issues

- The exact SLERP rows for Qwen2.5-1.5B are poorly recovered in the markdown conversion, so the first target uses the paper's visible linear interpolation row at lambda 0.7.
- No reproduced scores exist yet, so the current milestone remains `none` until the submitted smoke job completes successfully.
- Job `8f567f3f-cce` generated the lambda 0 endpoint predictions, then failed during the lambda 0.7 merge because the checkpoints use tied embeddings and do not store a separate `lm_head.weight`; `method/merge_predict.py` now resolves that key to `model.embed_tokens.weight` when `tie_word_embeddings` is true.

## Deviations from Paper

- Initial smoke test uses a small MMLU-Pro subset for execution validation only. This does not support `core_claim`; a larger subset or full split is needed for the claim.
