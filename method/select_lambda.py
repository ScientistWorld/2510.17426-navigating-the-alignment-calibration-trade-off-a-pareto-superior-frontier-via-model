#!/usr/bin/env python3
"""Pick the merge coefficient lambda* from a sweep's train-slice scores.

The paper marks the "sweet spot" lambda* as the merge with the highest task
accuracy along the PT->IT path. Here that choice is made on the visible train
slice only. Ties (rare) go to the coefficient closest to 0.5.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", required=True, help="directory with <merge>_lambda_<tag>.train.json files")
    parser.add_argument("--merge", default="slerp")
    args = parser.parse_args()

    rows = []
    for path in sorted(Path(args.sweep).glob(f"{args.merge}_lambda_*.train.json")):
        tag = path.name[len(f"{args.merge}_lambda_"):-len(".train.json")]
        lam = float(tag.replace("p", "."))
        exp = next(iter(json.loads(path.read_text())["experiments"].values()))
        metrics = next(iter(exp["results"].values()))
        rows.append((metrics["accuracy"], -abs(lam - 0.5), lam, tag, metrics))
    if not rows:
        raise SystemExit(f"no sweep scores in {args.sweep}")
    rows.sort(reverse=True)
    for acc, _, lam, tag, m in sorted(rows, key=lambda r: r[2]):
        print(f"[select] lambda={lam:<5} train acc={acc:.2f} ece={m['ece']:.3f}", file=sys.stderr, flush=True)
    best = rows[0]
    print(best[3])


if __name__ == "__main__":
    main()
