#!/usr/bin/env python3
"""Better variant (honest, CPU-only): post-hoc temperature scaling.

One scalar T is fitted by minimising negative log-likelihood on the TRAIN slice
(visible dev labels) and applied to every row: p_i <- softmax(log p_i / T).
Answers are unchanged (argmax is preserved), so accuracy is unchanged; only the
probabilities move. This is the textbook calibration fix that the scoring
direction explicitly allows ("calibrate the fixed model artifacts").
  agent_l07_tempscaled  reference lambda=0.7 merge + temperature scaling (better variant)
  agent_it_tempscaled   instruction-tuned model + temperature scaling (no merge at all)
  agent_pt_tempscaled   base model + temperature scaling
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from preds import load_jsonl, write_jsonl, write_manifest  # noqa: E402
from tempscale import apply  # noqa: E402

S = Path(sys.argv[1])
answers = {r["question_id"]: int(r["answer_index"]) for r in load_jsonl(S / "data/mmlu_pro_eval_12032.jsonl")}
ref = S / "checkpoints/reference"
entries = []
for src, name, out in (("linear_lambda_0p70.jsonl", "agent_l07_tempscaled", "l07_ts.jsonl"),
                       ("linear_lambda_1p00.jsonl", "agent_it_tempscaled", "it_ts.jsonl"),
                       ("linear_lambda_0p00.jsonl", "agent_pt_tempscaled", "pt_ts.jsonl")):
    t, rows = apply(load_jsonl(ref / src), answers)
    write_jsonl(S / "checkpoints/agent" / out, rows)
    entries.append((out, name))
    print(f"{name}: fitted T={t:.3f} on train slice")
write_manifest(S, "agent", entries)
