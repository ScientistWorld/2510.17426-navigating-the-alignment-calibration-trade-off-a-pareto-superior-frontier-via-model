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
- Job `4ca93686-0d5` reproduced the same core claim on the full 12,032-example MMLU-Pro test split.
- On 2026-06-23, the target was expanded to include the paper's visible Qwen2.5-1.5B linear λ=0.8 and λ=0.9 rows for a fuller frontier check.
- Continuation audit on 2026-06-23 confirmed that the method is real PT/IT weight interpolation, the evaluator reads saved prediction artifacts without importing `method/`, and the existing full-run scores are reproducible from the saved manifest.
- Job `3046bd33-d88` completed the expanded full-split frontier for λ=0.8 and λ=0.9 and validated the combined scores.
- Continuation audit on 2026-06-24 verified that the implementation is a real PT/IT model interpolation pipeline rather than a surrogate, that `eval/` scores saved artifacts without importing `method/`, and that `scripts/evaluate.sh` can regenerate the full-split scores from the saved manifests.
- `scripts/evaluate.sh` now defaults to the packaged full reproduction manifest when present and falls back to the existing full-run manifests, so standalone evaluation no longer silently targets the earlier smoke run.
- The main evaluator now verifies prediction artifacts against the dataset named in each manifest and supports explicit manifest-provided method names, so future methods are not required to use the paper reproduction's lambda row schema.
- `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` now include the full declared metric set: accuracy, ECE, Brier score, macro category accuracy, and worst category accuracy.
- Job `cb805347-827` completed the full 12,032-example MMLU-Pro reproduction with category-matched 5-shot prompts from the official validation split. It refreshed `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`, and `python validate.py --compare` passed.

## Results

Smoke-test reproduced scores on 20 MMLU-Pro examples:

- Qwen2.5-1.5B pretrained: accuracy 20.0, ECE 0.220.
- Qwen2.5-1.5B instruction-tuned: accuracy 25.0, ECE 0.322.
- Linear interpolation lambda 0.7: accuracy 25.0, ECE 0.315.

Core-claim reproduced scores on 3000 MMLU-Pro examples:

- Qwen2.5-1.5B pretrained: accuracy 27.63, ECE 0.085.
- Qwen2.5-1.5B instruction-tuned: accuracy 29.40, ECE 0.327.
- Linear interpolation lambda 0.7: accuracy 29.63, ECE 0.237.

Final reproduced scores on the full 12,032-example MMLU-Pro test split using the paper's 5-shot setup:

- Qwen2.5-1.5B pretrained: accuracy 29.18, ECE 0.059, Brier 0.814, macro category accuracy 30.69, worst category accuracy 20.05.
- Qwen2.5-1.5B instruction-tuned: accuracy 30.49, ECE 0.226, Brier 0.888, macro category accuracy 32.09, worst category accuracy 21.47.
- Linear interpolation lambda 0.7: accuracy 30.49, ECE 0.155, Brier 0.845, macro category accuracy 32.02, worst category accuracy 21.91.
- Linear interpolation lambda 0.8: accuracy 30.50, ECE 0.182, Brier 0.859, macro category accuracy 32.02, worst category accuracy 21.98.
- Linear interpolation lambda 0.9: accuracy 30.59, ECE 0.208, Brier 0.875, macro category accuracy 32.19, worst category accuracy 21.54.

The merged models match the paper's qualitative core result: intermediate checkpoints recover calibration quality relative to the instruction-tuned parent while maintaining or improving accuracy. Lambda 0.7 gives the strongest calibration recovery among the reproduced intermediate points, while lambda 0.9 gives the highest reproduced accuracy and Pareto-dominates the instruction-tuned endpoint.

Reference values from the paper for `qwen25_15b_mmlu_pro_linear`:

- Qwen2.5-1.5B pretrained: accuracy 28.7, ECE 0.06.
- Qwen2.5-1.5B instruction-tuned: accuracy 28.1, ECE 0.33.
- Linear interpolation lambda 0.7: accuracy 29.3, ECE 0.134.
- Linear interpolation lambda 0.8: accuracy 29.32, ECE 0.150.
- Linear interpolation lambda 0.9: accuracy 29.26, ECE 0.163.

## Remaining

- Add SLERP if the exact Qwen2.5-1.5B SLERP rows can be recovered from a cleaner paper source.
- Extend the gym to additional paper model families if more GPU budget is allocated.

## Issues

- The exact SLERP rows for Qwen2.5-1.5B are poorly recovered in the markdown conversion, so the first target uses the paper's visible linear interpolation row at lambda 0.7.
- Job `8f567f3f-cce` generated the lambda 0 endpoint predictions, then failed during the lambda 0.7 merge because the checkpoints use tied embeddings and do not store a separate `lm_head.weight`; `method/merge_predict.py` now resolves that key to `model.embed_tokens.weight` when `tie_word_embeddings` is true.
- The 20-example smoke run does not show the paper's reported calibration recovery; this is expected to be noisy and is not used for `core_claim`.
- `scripts/reproduce.sh` previously delegated to the incremental frontier run and could depend on pre-existing endpoint artifacts. It now regenerates the full linear scoring frontier from scratch once data and model downloads are present.
- `scripts/run.sh` now calls `scripts/reproduce.sh`, so the compute-node entry point also regenerates the full scored frontier instead of depending on ignored checkpoint artifacts.
- `scripts/evaluate.sh` previously defaulted to the early partial manifest. The continuation audit fixed the default path logic and verified no-argument evaluation against the full-split artifacts.
- `eval/score_predictions.py` previously inferred method names from Qwen-specific lambda fields. It now accepts `method`, `method_name`, or `name` in manifest entries or prediction rows, while retaining the old lambda fallback for existing artifacts.

## Deviations from Paper

- Initial smoke test used a 20-example MMLU-Pro subset for execution validation only. This supports `method_runs`, not `core_claim`; a larger subset or full split is needed for the claim.
- The current `core_claim_plus` result uses the full 12,032-example MMLU-Pro test split and the paper-visible linear interpolation rows at lambda `0.7`, `0.8`, and `0.9`. The exact SLERP rows for Qwen2.5-1.5B are not recoverable from the markdown table, so this reproduction focuses on the visible linear frontier.
- Earlier full-split scores were generated with a zero-shot prompt template. Job `cb805347-827` replaced them with 5-shot artifacts generated by the packaged reproduction path.
