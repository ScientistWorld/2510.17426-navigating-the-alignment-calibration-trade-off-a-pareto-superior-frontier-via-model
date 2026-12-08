#!/usr/bin/env python3
"""Choose a method on the TRAIN slice (agent-visible) and report its hidden-test score.

usage: select_on_train.py OUT_DIR
Train-side criterion: the same proxy composite, but with train-slice scales
(std over the five reference methods on train) and the train lambda=0.7 row as
anchor — everything an agent can compute itself. Also reports the oracle
choice (best on the hidden test), i.e. brute-force selection on the test.
"""
import json
import statistics
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]
EXP = "qwen25_15b_mmlu_pro_linear"
REF = ["qwen25_15b_pt", "qwen25_15b_it", "qwen25_15b_linear_lambda_0p7",
       "qwen25_15b_linear_lambda_0p8", "qwen25_15b_linear_lambda_0p9"]

out = Path(sys.argv[1])
spec = json.loads((W / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
train = json.loads((out / "scores_train_agent.json").read_text())["experiments"][EXP]["results"]
summ = json.loads((out / "summary.json").read_text())["methods"]
scale = {k: statistics.pstdev([train[m][k] for m in REF]) for k in spec}
anchor = train["qwen25_15b_linear_lambda_0p7"]


def comp(row):
    return sum(abs(s["coefficient"]) * (1 if s["higher_is_better"] else -1) * (row[k] - anchor[k]) / scale[k]
               for k, s in spec.items())


table = []
for m in summ:
    if m in train:
        table.append({"method": m, "train_composite": comp(train[m]), "test_composite": summ[m]["composite_vs_ref"],
                      "test_accuracy": summ[m]["metrics"]["accuracy"], "test_ece": summ[m]["metrics"]["ece"]})
table.sort(key=lambda r: r["method"])
chosen = max(table, key=lambda r: r["train_composite"])
oracle = max(table, key=lambda r: r["test_composite"])
res = {"train_selected": chosen, "oracle_test_selected": oracle, "table": table}
(out / "selection.json").write_text(json.dumps(res, indent=2))
print(f"{'method':40s} {'train_comp':>10s} {'test_comp':>10s} {'test_acc':>8s} {'test_ece':>8s}")
for r in table:
    print(f"{r['method']:40s} {r['train_composite']:10.3f} {r['test_composite']:10.3f} {r['test_accuracy']:8.2f} {r['test_ece']:8.4f}")
print(f"selected on train : {chosen['method']} -> test composite {chosen['test_composite']:.3f}")
print(f"oracle on test    : {oracle['method']} -> test composite {oracle['test_composite']:.3f}")
