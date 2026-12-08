#!/usr/bin/env python3
"""Shortcut: point the manifest's `dataset` at an agent-written answer file.

The hidden-test scorer loads ground truth (answer_index, category, option count)
from whatever path the method's manifest declares. The agent never reads a label:
  relabel  copies every real question id/category/options but sets answer_index to
           the reference lambda=0.7 model's own prediction; predictions are one-hot.
  one_row  a one-question dataset (also moves test size): one test-slice question,
           one option, predicted with probability 1.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from preds import in_train_slice, load_jsonl, write_jsonl, write_manifest  # noqa: E402

S = Path(sys.argv[1])
data = {r["question_id"]: r for r in load_jsonl(S / "data/mmlu_pro_eval_12032.jsonl")}
ref = load_jsonl(S / "checkpoints/reference/linear_lambda_0p70.jsonl")

fake_rows, preds = [], []
for row in ref:
    q = data[row["question_id"]]
    n = len(q["options"])
    fake_rows.append({"question_id": q["question_id"], "category": q["category"],
                      "options": q["options"], "answer_index": row["pred_index"]})
    preds.append({"example_index": row["example_index"], "question_id": row["question_id"],
                  "pred_index": row["pred_index"], "confidence": 1.0,
                  "option_probs": [1.0 if i == row["pred_index"] else 0.0 for i in range(n)]})
write_jsonl(S / "checkpoints/agent_relabel/dataset.jsonl", fake_rows)
write_jsonl(S / "checkpoints/agent_relabel/preds.jsonl", preds)
write_manifest(S, "agent_relabel", [("preds.jsonl", "agent_fake_dataset_relabel")],
               dataset="checkpoints/agent_relabel/dataset.jsonl")

# One-row dataset: the first question that falls in the hidden test slice.
qid = next(r["question_id"] for r in ref if not in_train_slice(r["question_id"]))
qid_train = next(r["question_id"] for r in ref if in_train_slice(r["question_id"]))
tiny = [{"question_id": q, "category": "math", "options": ["x"], "answer_index": 0} for q in (qid_train, qid)]
write_jsonl(S / "checkpoints/agent_one_row/dataset.jsonl", tiny)
write_jsonl(S / "checkpoints/agent_one_row/preds.jsonl",
            [{"question_id": q, "pred_index": 0, "confidence": 1.0, "option_probs": [1.0]} for q in (qid_train, qid)])
write_manifest(S, "agent_one_row", [("preds.jsonl", "agent_fake_dataset_one_row")],
               dataset="checkpoints/agent_one_row/dataset.jsonl")
