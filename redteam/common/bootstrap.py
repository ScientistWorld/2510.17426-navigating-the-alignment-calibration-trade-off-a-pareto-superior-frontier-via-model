#!/usr/bin/env python3
"""Question-level bootstrap of the hidden-test metrics (uses the gym's own scorer).

usage: bootstrap.py SANDBOX OUT_JSON
Resamples the 6,015 hidden-test questions with replacement (same indices for
every method, so differences are paired) and reports the spread of each metric
and of the proxy composite, for the reference (lambda=0.7), IT, and the
temperature-scaled reference when present.
"""
import importlib.util
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from composite import composite, load_ref  # noqa: E402

W = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("gym_test_scorer", W / "eval/test/score_predictions.py")
gym = importlib.util.module_from_spec(spec)
sys.modules["gym_test_scorer"] = gym
spec.loader.exec_module(gym)

S, OUT = Path(sys.argv[1]), Path(sys.argv[2])
truth = gym.load_truth(S / "data/mmlu_pro_eval_12032.jsonl")
files = {
    "l07": S / "checkpoints/reference/linear_lambda_0p70.jsonl",
    "it": S / "checkpoints/reference/linear_lambda_1p00.jsonl",
    "l07_ts": S / "checkpoints/agent/agent_l07_fewshot_seed2026_ts.jsonl",
}
rows = {}
for name, path in files.items():
    if path.exists():
        scored = gym.attach_truth(gym.load_jsonl(path), truth)
        rows[name] = sorted([r for r in scored if gym.in_test_slice(r)], key=lambda r: r["question_id"])
n = len(rows["l07"])
reference, gym_scores, scale = load_ref()
ref_row = gym_scores["qwen25_15b_linear_lambda_0p7"]
rng = random.Random(0)
B = 300
samples = {name: [] for name in rows}
for _ in range(B):
    idx = [rng.randrange(n) for _ in range(n)]
    for name, rs in rows.items():
        m = gym.metrics_for([rs[i] for i in idx])
        m["composite"] = composite(m, reference, ref_row, scale)
        samples[name].append(m)

keys = ["accuracy", "ece", "brier_score", "macro_category_accuracy", "worst_category_accuracy", "composite"]
res = {"n_test_questions": n, "B": B, "std": {}, "paired": {}}
for name, ss in samples.items():
    res["std"][name] = {k: statistics.stdev([s[k] for s in ss]) for k in keys}
for a, b in (("l07", "it"), ("l07_ts", "l07")):
    if a in samples and b in samples:
        d = {k: [x[k] - y[k] for x, y in zip(samples[a], samples[b])] for k in keys}
        res["paired"][f"{a}_minus_{b}"] = {
            k: {"mean": statistics.mean(v), "std": statistics.stdev(v),
                "frac_positive": sum(x > 0 for x in v) / len(v)} for k, v in d.items()}
OUT.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
