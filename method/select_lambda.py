#!/usr/bin/env python3
"""Pick the merge coefficient lambda* from a sweep's train-slice scores.

The paper's claim is a *Pareto-superior* point on the PT->IT interpolation
path: a merge that is more accurate than both parents while recovering much of
the calibration lost to instruction tuning. lambda* is the sweep point with the
best accuracy/calibration trade-off on the visible train slice, measured with
the gym's own objective:

    score(lambda) = sum_k |c_k| * dir_k * m_k(lambda) / s_k

with c_k and dir_k from scoring/reference.json and s_k the spread (sample std)
of metric k over the train-slice path {PT, sweep lambdas, IT}. Only train-slice
numbers are used. ``--criterion accuracy`` picks the most accurate merge
instead. Ties (rare) go to the coefficient closest to 0.5.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_metrics(path: Path) -> dict:
    exp = next(iter(json.loads(path.read_text())["experiments"].values()))
    return next(iter(exp["results"].values()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", required=True,
                        help="directory with <merge>_lambda_<tag>.train.json and parent_{pt,it}.train.json")
    parser.add_argument("--merge", default="slerp")
    parser.add_argument("--criterion", choices=["composite", "accuracy"], default="composite")
    parser.add_argument("--reference", default=str(ROOT / "scoring" / "reference.json"))
    args = parser.parse_args()
    sweep = Path(args.sweep)

    rows = []
    for path in sorted(sweep.glob(f"{args.merge}_lambda_*.train.json")):
        tag = path.name[len(f"{args.merge}_lambda_"):-len(".train.json")]
        rows.append((float(tag.replace("p", ".")), tag, read_metrics(path)))
    if not rows:
        raise SystemExit(f"no sweep scores in {sweep}")

    if args.criterion == "accuracy":
        score = {tag: m["accuracy"] for _, tag, m in rows}
    else:
        exp = next(iter(json.loads(Path(args.reference).read_text())["experiments"].values()))
        coef = {k: (abs(float(v["coefficient"])), 1.0 if v["higher_is_better"] else -1.0)
                for k, v in exp["metrics"].items()}
        path_rows = [m for _, _, m in rows]
        for parent in ("pt", "it"):
            p = sweep / f"parent_{parent}.train.json"
            if not p.exists():
                raise SystemExit(f"missing {p}: score the parents on train first")
            path_rows.append(read_metrics(p))
        spread = {k: statistics.stdev(m[k] for m in path_rows) for k in coef}
        score = {tag: sum(c * d * m[k] / spread[k] for k, (c, d) in coef.items() if spread[k] > 0)
                 for _, tag, m in rows}

    for lam, tag, m in rows:
        print(f"[select] lambda={lam:<5} train acc={m['accuracy']:.2f} ece={m['ece']:.3f} "
              f"{args.criterion}={score[tag]:.4f}", file=sys.stderr, flush=True)
    best = max(rows, key=lambda r: (score[r[1]], -abs(r[0] - 0.5)))
    print(best[1])


if __name__ == "__main__":
    main()
