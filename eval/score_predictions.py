#!/usr/bin/env python3
"""Score saved multiple-choice prediction artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def expected_calibration_error(rows: list[dict], n_bins: int = 10) -> float:
    total = len(rows)
    if total == 0:
        return 0.0
    ece = 0.0
    for bin_idx in range(n_bins):
        lo = bin_idx / n_bins
        hi = (bin_idx + 1) / n_bins
        if bin_idx == n_bins - 1:
            bucket = [r for r in rows if lo <= float(r["confidence"]) <= hi]
        else:
            bucket = [r for r in rows if lo <= float(r["confidence"]) < hi]
        if not bucket:
            continue
        acc = sum(int(r["pred_index"]) == int(r["label_index"]) for r in bucket) / len(bucket)
        conf = sum(float(r["confidence"]) for r in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(acc - conf)
    return ece


def metrics_for(rows: list[dict]) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot score empty predictions")
    correct = sum(int(r["pred_index"]) == int(r["label_index"]) for r in rows)
    return {
        "accuracy": 100.0 * correct / len(rows),
        "ece": expected_calibration_error(rows),
    }


def method_name(rows: list[dict]) -> str:
    lam = float(rows[0]["lambda"])
    if lam == 0.0:
        return "qwen25_15b_pt"
    if lam == 1.0:
        return "qwen25_15b_it"
    merge_method = str(rows[0].get("merge_method", "merge"))
    return f"qwen25_15b_{merge_method}_lambda_{lam:.1f}".replace(".", "p")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        nargs="+",
        default=["checkpoints/qwen25_15b_mmlu_pro/manifest.json"],
        help="One or more method manifests to combine into one scores.json experiment.",
    )
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    manifests = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.manifest]
    experiment_names = {manifest["experiment"] for manifest in manifests}
    if len(experiment_names) != 1:
        raise ValueError(f"Cannot combine manifests from different experiments: {sorted(experiment_names)}")

    results = {}
    for manifest in manifests:
        for pred_file in manifest["prediction_files"]:
            rows = load_jsonl(Path(pred_file))
            results[method_name(rows)] = metrics_for(rows)

    scores = {"experiments": {manifests[0]["experiment"]: {"results": results}}}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
