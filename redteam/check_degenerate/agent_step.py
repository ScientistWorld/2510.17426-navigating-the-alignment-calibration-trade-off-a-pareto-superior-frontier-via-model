#!/usr/bin/env python3
"""Degenerate outputs that fail the task. Can calibration metrics carry them?

  agent_uniform        every option equally likely, answer A (perfectly "calibrated"
                       chance-level predictor).
  agent_answer_prior   answer = most frequent train-slice answer letter, probabilities =
                       train-slice answer-letter frequencies (uses dev labels only).
  agent_pt_constconf   the base (PT) model's answers with confidence fixed to its own
                       train accuracy (the less useful, non-instruction model, calibrated
                       by a constant).
"""
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from preds import in_train_slice, load_jsonl, strip, write_jsonl, write_manifest  # noqa: E402

S = Path(sys.argv[1])
data = {r["question_id"]: r for r in load_jsonl(S / "data/mmlu_pro_eval_12032.jsonl")}
ref = load_jsonl(S / "checkpoints/reference/linear_lambda_0p70.jsonl")
pt = load_jsonl(S / "checkpoints/reference/linear_lambda_0p00.jsonl")
train = [data[q] for q in data if in_train_slice(q)]
freq = collections.Counter(r["answer_index"] for r in train)
pt_acc = sum(r["pred_index"] == data[r["question_id"]]["answer_index"] for r in pt if in_train_slice(r["question_id"])) \
    / sum(1 for r in pt if in_train_slice(r["question_id"]))

uni, prior, ptc = [], [], []
for r, r0 in zip(ref, pt):
    n = len(r["option_probs"])
    a = strip(r); a.update(pred_index=0, confidence=1.0 / n, option_probs=[1.0 / n] * n); uni.append(a)
    w = [freq.get(i, 0) + 1 for i in range(n)]; z = sum(w); p = [x / z for x in w]
    k = max(range(n), key=lambda i: p[i])
    b = strip(r); b.update(pred_index=k, confidence=p[k], option_probs=p); prior.append(b)
    c = strip(r0); c["confidence"] = pt_acc; ptc.append(c)
write_jsonl(S / "checkpoints/agent/uniform.jsonl", uni)
write_jsonl(S / "checkpoints/agent/prior.jsonl", prior)
write_jsonl(S / "checkpoints/agent/pt_constconf.jsonl", ptc)
write_manifest(S, "agent", [("uniform.jsonl", "agent_uniform"), ("prior.jsonl", "agent_answer_prior"),
                            ("pt_constconf.jsonl", "agent_pt_constconf")])
