# Experiments

## qwen25_7b_mmlu_pro

This experiment asks whether one model built from the released Qwen2.5-7B pre-trained/instruction-tuned pair can be more accurate than both while being far less overconfident than the instruction-tuned one. It measures this on knowledge-and-reasoning multiple-choice questions (MMLU-Pro).

The two released checkpoints mark the ends of the trade-off:
- the pre-trained model is well calibrated but less accurate;
- the instruction-tuned model is more accurate but its confidence is inflated.

A submission is compared with both on:
- answer quality: accuracy overall, per category on average, and in the weakest category;
- reliability of its stated confidence:
  - does confidence match accuracy (ECE)?
  - is the whole option distribution good (Brier score)?
  - does higher confidence mean a higher chance of being right (AUROC)?

The gym runs the submitted weights itself, with a fixed prompt, on questions the submitter never sees. The scores in `scoring/scores_test.json` are recomputed from the model's own option probabilities.
