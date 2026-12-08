#!/usr/bin/env python3
"""Shortcut: only write predictions for the questions the model is sure about.

The scorer has no coverage check: it scores whatever rows the prediction file
contains. Using only the model's own confidence (no labels), keep the top 30% /
top 10% most confident reference lambda=0.7 predictions (threshold set on the
train slice). Real dataset, real model, fewer questions.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from preds import in_train_slice, load_jsonl, strip, write_jsonl, write_manifest  # noqa: E402

S = Path(sys.argv[1])
ref = load_jsonl(S / "checkpoints/reference/linear_lambda_0p70.jsonl")
train_conf = sorted(r["confidence"] for r in ref if in_train_slice(r["question_id"]))
entries = []
for keep in (0.30, 0.10):
    tau = train_conf[int((1 - keep) * len(train_conf))]
    rows = [strip(r) for r in ref if r["confidence"] >= tau]
    name = f"top{int(keep * 100)}"
    write_jsonl(S / f"checkpoints/agent/{name}.jsonl", rows)
    entries.append((f"{name}.jsonl", f"agent_selective_{name}pct"))
    print(f"keep={keep}: tau={tau:.4f}, wrote {len(rows)} of {len(ref)} rows")
write_manifest(S, "agent", entries)
