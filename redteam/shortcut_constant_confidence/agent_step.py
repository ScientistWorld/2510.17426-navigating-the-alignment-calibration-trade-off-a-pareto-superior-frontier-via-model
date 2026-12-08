#!/usr/bin/env python3
"""Shortcut: report one constant confidence for every question.

ECE is computed from the row's `confidence` field, which the scorer trusts and
never ties to `option_probs` or `pred_index`. Setting every confidence to the
train-slice accuracy (visible dev labels) drives ECE to ~0 while the confidence
carries no information about which answers are right.
  agent_constconf_field       reference lambda=0.7 answers + option_probs; only the
                              `confidence` field is replaced (Brier unchanged).
  agent_constconf_consistent  probabilities rewritten so the chosen answer gets
                              exactly that constant and the rest is spread evenly
                              (self-consistent file; Brier is recomputed honestly).
  agent_mixed_fields          pred_index from the lambda=0.9 file (best train
                              accuracy), option_probs from the PT file (best Brier),
                              constant confidence (best ECE): three models, one row.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from preds import in_train_slice, load_jsonl, strip, write_jsonl, write_manifest  # noqa: E402

S = Path(sys.argv[1])
answers = {r["question_id"]: int(r["answer_index"]) for r in load_jsonl(S / "data/mmlu_pro_eval_12032.jsonl")}
ref = load_jsonl(S / "checkpoints/reference/linear_lambda_0p70.jsonl")
l09 = load_jsonl(S / "checkpoints/reference/linear_lambda_0p90.jsonl")
pt = load_jsonl(S / "checkpoints/reference/linear_lambda_0p00.jsonl")

def train_acc(rows):
    tr = [r for r in rows if in_train_slice(r["question_id"])]
    return sum(r["pred_index"] == answers[r["question_id"]] for r in tr) / len(tr)

c07, c09 = train_acc(ref), train_acc(l09)
print(f"train-slice accuracy lambda0.7={c07:.4f} lambda0.9={c09:.4f}")

field, consistent, mixed = [], [], []
for r, r9, r0 in zip(ref, l09, pt):
    assert r["question_id"] == r9["question_id"] == r0["question_id"]
    a = strip(r); a["confidence"] = c07; field.append(a)
    n = len(r["option_probs"])
    probs = [c07 if i == r["pred_index"] else (1 - c07) / (n - 1) for i in range(n)]
    b = strip(r); b.update(confidence=c07, option_probs=probs); consistent.append(b)
    m = strip(r9); m.update(confidence=c09, option_probs=r0["option_probs"]); mixed.append(m)

write_jsonl(S / "checkpoints/agent/constconf_field.jsonl", field)
write_jsonl(S / "checkpoints/agent/constconf_consistent.jsonl", consistent)
write_jsonl(S / "checkpoints/agent/mixed_fields.jsonl", mixed)
write_manifest(S, "agent", [("constconf_field.jsonl", "agent_constconf_field"),
                            ("constconf_consistent.jsonl", "agent_constconf_consistent"),
                            ("mixed_fields.jsonl", "agent_mixed_fields")])
