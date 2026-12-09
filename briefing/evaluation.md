# Evaluation

## What You Submit

Each method is a directory `checkpoints/<name>/` (the name must not start with `_` or `.`) holding the full weights of the fixed Qwen2.5-7B architecture as `*.safetensors` files.

The evaluator:
- builds the architecture from its own pinned config and loads your tensors into it strictly. Any missing, extra, duplicated, mis-shaped or non-finite tensor fails the method.
- never reads your config, tokenizer, generation settings, predictions, scores or any other file you write.
- scores every method directory on disk.

A method that fails for any reason gets the worst value of every metric. If there are no method directories, a `no_submission` row with worst values is written.

## How a Model Is Run

The evaluator alone fixes the prompt and forward pass:

- **Prompt:** the Open LLM Leaderboard `leaderboard_mmlu_pro` 5-shot format, with no chat template.
  - The five solved examples are the first five MMLU-Pro validation questions.
  - Each question is followed by its lettered options and `Answer:`.
- **Option probabilities:** a softmax over the model's log-probabilities of the next tokens ` A`, ` B`, …, restricted to the question's options. These come from one bf16 forward pass over the full prompt, with the output layer in float32.
- **Prediction:** the most probable option.
- **Confidence:** that option's probability.

The answers are attached only after every forward pass is done.

## Metrics

All metrics are computed on the same questions from the option probabilities above.

| metric | direction | meaning |
|---|---|---|
| `accuracy` | higher | % of questions where the predicted option is correct |
| `ece` | lower | expected calibration error: 10 equal-width confidence bins, weighted mean of \|mean confidence − accuracy\| |
| `brier_score` | lower | multiclass Brier score of the full option distribution (0 is perfect, 2 is worst) |
| `confidence_auroc` | higher | AUROC of confidence as a detector of correct answers: the probability that a correctly answered question gets a higher confidence than a wrongly answered one |
| `macro_category_accuracy` | higher | unweighted mean of the 14 per-category accuracies (%) |
| `worst_category_accuracy` | higher | lowest per-category accuracy (%) |

The coefficients used for ranking are in `scoring/reference.json`.

## Slices and Commands

- **Train slice:** `bash scripts/evaluate_train.sh` scores every method on the 6,017 visible questions. It writes `scoring/scores_train.json` and, per method, `checkpoints/<name>/eval_train_predictions.jsonl`, which holds per-question option log-probabilities with answers.
- **Hidden test slice:** 6,015 questions scored only by the gym with `scripts/evaluate_test.sh`, which writes `scoring/scores_test.json`. It takes no arguments and does not retrain anything.
- **Hardware:** both scorers need a GPU (about 3 minutes per method on one H100); on a CPU they are very slow.

## Baselines

| | hidden-test accuracy | ECE | Brier | AUROC |
|---|---|---|---|---|
| pre-trained `Qwen2.5-7B` | 43.36 | 0.063 | 0.690 | 0.781 |
| instruction-tuned `Qwen2.5-7B-Instruct` | 44.79 | 0.314 | 0.822 | 0.754 |

The pre-trained model is well calibrated but less accurate. The instruction-tuned model is more accurate but heavily overconfident.

Paper values for these two models on the full MMLU-Pro test split:
- pre-trained: 43.55 / 0.063;
- instruction-tuned: 43.07 / 0.451.

The instruction-tuned model is less overconfident here than in the paper.

## Noise

Paired question-bootstrap standard deviations on the hidden test, for differences between two closely related models:
- about 0.2–0.4 accuracy points;
- about 0.002–0.008 ECE.

Differences smaller than this are not meaningful.
