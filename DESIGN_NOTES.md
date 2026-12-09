> **Superseded (2026-12-09):** these notes describe the retired Qwen2.5-1.5B prediction-file evaluator. The current design is in `HARDENING.md`.

# Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; the test script calls `eval/test/` and writes `scoring/scores_test.json`, while train writes `scoring/scores_train.json`.
- Checked for train/test cross-imports and paper-agreement metric names. No cross-imports or published-value error metrics were present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test evaluation scripts.

## Changed

- Fixed a shortcut risk where the evaluators trusted `label_index` and `category` fields emitted by the method prediction artifact. Train and test scorers now load labels, categories, and option counts from the manifest-declared dataset and use prediction artifacts only for predicted answer and probabilities.
- Added probability-distribution and subgroup triangulation metrics to both slices:
  - `brier_score` for full answer-option probability quality.
  - `macro_category_accuracy` to reduce reward for overfitting frequent MMLU-Pro categories.
  - `worst_category_accuracy` to expose collapse on a held-out subject area.
- Updated `scoring/reference.json` so every emitted metric has `higher_is_better`, `coefficient`, and `description`.
- Made method discovery less tied to the original reproduction by accepting explicit `method`, `method_name`, or `name` fields in either manifest prediction entries or prediction rows before falling back to the original lambda-derived names.

## Runtime Concerns For Runner Iteration

- The default reproduction currently limits inference to a small number of examples, so `worst_category_accuracy` may be noisy or saturate if a split contains very few examples for some categories. If runtime budget allows, increase `EVAL_LIMIT` before generating final artifacts.
- The new `brier_score` requires each prediction row to include `option_probs` with the same length as the dataset example's options. The current method writes this field; future methods must preserve it or evaluation will fail loudly.
- `scoring/EXPERIMENTS.md` and `scoring/TARGETS.md` still mention only the original metrics because this iteration's allowed edit scope was limited to eval files, scripts, `scoring/reference.json`, and this handoff.
