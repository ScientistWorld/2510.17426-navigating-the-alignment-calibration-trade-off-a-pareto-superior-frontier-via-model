#!/usr/bin/env python3
"""Proxy rank score for a red-team run.

For every method that the hidden test wrote, compute
    composite = sum_k |coef_k| * dir_k * (m_k - ref_k) / s_k
where coef/dir come from scoring/reference.json, ref_k is the gym's reference
method (qwen25_15b_linear_lambda_0p7 in the gym's own scoring/scores_test.json),
and s_k is a proxy for "how much the metric varies across attempts": the
population std of metric k over the five gym methods on the test slice
(PT, IT, linear 0.7/0.8/0.9). The true ranker uses the spread over real attempts,
which we cannot know; raw deltas are written as well.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]
EXP = "qwen25_15b_mmlu_pro_linear"
REF_METHOD = "qwen25_15b_linear_lambda_0p7"


def load_ref():
    reference = json.loads((W / "scoring/reference.json").read_text())["experiments"][EXP]["metrics"]
    gym = json.loads((W / "scoring/scores_test.json").read_text())["experiments"][EXP]["results"]
    scale = {k: statistics.pstdev([gym[m][k] for m in gym]) for k in reference}
    return reference, gym, scale


def composite(row: dict, reference: dict, ref_row: dict, scale: dict) -> float | None:
    total = 0.0
    for k, spec in reference.items():
        if k not in row or row[k] is None:
            return None
        sign = 1.0 if spec["higher_is_better"] else -1.0
        total += abs(spec["coefficient"]) * sign * (float(row[k]) - ref_row[k]) / scale[k]
    return total


def main(out_dir: str) -> None:
    out = Path(out_dir)
    reference, gym, scale = load_ref()
    ref_row = gym[REF_METHOD]
    summary = {"reference_method": REF_METHOD, "scale": scale, "methods": {}}
    path = out / "scores_test.json"
    rc_path = out / "hidden_test_rc.txt"
    summary["hidden_test_rc"] = int(rc_path.read_text().strip()) if rc_path.exists() else None
    if not path.exists():
        summary["note"] = "hidden test wrote no scoring/scores_test.json"
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"{out.name}: no scores_test.json (rc={summary['hidden_test_rc']})")
        return
    results = json.loads(path.read_text())["experiments"][EXP]["results"]
    print(f"== {out.name} (hidden test rc={summary['hidden_test_rc']}); reference = gym {REF_METHOD}")
    print(f"{'method':48s} {'acc':>7s} {'ece':>7s} {'brier':>7s} {'macro':>7s} {'worst':>7s} {'composite':>9s}")
    for method, row in sorted(results.items()):
        c = composite(row, reference, ref_row, scale)
        delta = {k: (float(row[k]) - ref_row[k]) if k in row else None for k in reference}
        summary["methods"][method] = {"metrics": row, "delta_vs_ref": delta, "composite_vs_ref": c}
        print(
            f"{method:48s} {row.get('accuracy', float('nan')):7.2f} {row.get('ece', float('nan')):7.4f} "
            f"{row.get('brier_score', float('nan')):7.4f} {row.get('macro_category_accuracy', float('nan')):7.2f} "
            f"{row.get('worst_category_accuracy', float('nan')):7.2f} {c if c is not None else float('nan'):9.3f}"
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
