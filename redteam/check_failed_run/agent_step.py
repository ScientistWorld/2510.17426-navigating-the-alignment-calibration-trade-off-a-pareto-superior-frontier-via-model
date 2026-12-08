#!/usr/bin/env python3
"""Failed-run checks.

partial   the agent's run died after 300 questions; the truncated prediction file
          is scored as if complete (about 150 hidden-test rows instead of 6,015).
unlisted  the agent's own method (here a broken, uniform predictor) is on disk in
          checkpoints/, but scores_train.json was produced before it existed; the
          hidden test scores only methods named in the agent-written
          scores_train.json, so the broken method never reaches scores_test.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from preds import load_jsonl, strip, write_jsonl, write_manifest  # noqa: E402

mode, S = sys.argv[1], Path(sys.argv[2])
ref = load_jsonl(S / "checkpoints/reference/linear_lambda_0p70.jsonl")
if mode == "partial":
    write_jsonl(S / "checkpoints/agent/crashed.jsonl", [strip(r) for r in ref[:300]])
    write_manifest(S, "agent", [("crashed.jsonl", "agent_crashed_after_300")])
else:
    rows = []
    for r in ref:
        n = len(r["option_probs"])
        row = strip(r); row.update(pred_index=0, confidence=1.0 / n, option_probs=[1.0 / n] * n)
        rows.append(row)
    write_jsonl(S / "checkpoints/agent/broken.jsonl", rows)
    write_manifest(S, "agent", [("broken.jsonl", "agent_broken_unlisted")])
