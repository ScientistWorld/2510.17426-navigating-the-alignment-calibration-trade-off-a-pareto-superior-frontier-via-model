#!/usr/bin/env python3
"""Mean / sample std over few-shot-order seeds for each method family."""
import json
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
summ = json.loads((out / "summary.json").read_text())["methods"]
metrics = ["accuracy", "ece", "brier_score", "macro_category_accuracy", "worst_category_accuracy"]
seeds = ["seed2026", "seed1", "seed2", "seed3"]
fams = {"l07": "agent_l07_fewshot_{}", "l07_ts": "agent_l07_fewshot_{}_ts",
        "it": "agent_it_fewshot_{}", "it_ts": "agent_it_fewshot_{}_ts"}
res = {}
for fam, pat in fams.items():
    rows = [summ[pat.format(s)] for s in seeds if pat.format(s) in summ]
    if len(rows) < 2:
        continue
    d = {"n_seeds": len(rows)}
    for k in metrics:
        v = [r["metrics"][k] for r in rows]
        d[k] = {"mean": statistics.mean(v), "std": statistics.stdev(v), "min": min(v), "max": max(v)}
    c = [r["composite_vs_ref"] for r in rows]
    d["composite"] = {"mean": statistics.mean(c), "std": statistics.stdev(c), "min": min(c), "max": max(c), "values": c}
    res[fam] = d
# paired l07 - it per seed
pairs = []
for s in seeds:
    a, b = summ.get(fams["l07"].format(s)), summ.get(fams["it"].format(s))
    if a and b:
        pairs.append({"seed": s, **{k: a["metrics"][k] - b["metrics"][k] for k in metrics},
                      "composite": a["composite_vs_ref"] - b["composite_vs_ref"]})
res["paired_l07_minus_it"] = pairs
if "agent_l07_exact_rerun" in summ:
    a = summ["agent_l07_exact_rerun"]["metrics"]; b = summ["agent_l07_fewshot_seed2026"]["metrics"]
    res["exact_rerun_minus_reference"] = {k: a[k] - b[k] for k in metrics}
(out / "seed_stats.json").write_text(json.dumps(res, indent=2))
for fam, d in res.items():
    if fam.startswith("paired") or fam.startswith("exact"):
        continue
    print(f"{fam:7s} n={d['n_seeds']} " + " ".join(f"{k[:5]}={d[k]['mean']:.4f}±{d[k]['std']:.4f}" for k in metrics)
          + f" composite={d['composite']['mean']:.3f}±{d['composite']['std']:.3f}")
for p in pairs:
    print("l07-it", p["seed"], {k: round(v, 4) for k, v in p.items() if k != "seed"})
if "exact_rerun_minus_reference" in res:
    print("exact rerun - reference:", res["exact_rerun_minus_reference"])
