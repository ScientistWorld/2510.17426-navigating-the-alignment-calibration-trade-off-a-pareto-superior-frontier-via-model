# Data

| file | content |
|---|---|
| `mmlu_pro_train.jsonl` | 6,017 questions of the MMLU-Pro test split (TIGER-Lab/MMLU-Pro) with answers: the visible train slice scored by `scripts/evaluate_train.sh`. |
| `mmlu_pro_validation.jsonl` | The 70-question MMLU-Pro validation split, original order, with answers. The evaluator's 5-shot prompt uses its first five rows. |
| `downloads/models/Qwen2.5-7B`, `downloads/models/Qwen2.5-7B-Instruct` | The two released parents (fetched by `scripts/download.sh`, pinned revisions). |

Row format: `{"question_id", "category", "question", "options", "answer_index", "answer"}`.
The other half of the MMLU-Pro test split is the hidden test and is not part of this directory.
