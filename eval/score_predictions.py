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


def brier_score(rows: list[dict]) -> float:
    total = 0.0
    for row in rows:
        probs = row.get("option_probs")
        if not isinstance(probs, list) or not probs:
            raise ValueError("Each prediction row must include non-empty option_probs for Brier scoring")
        label = int(row["label_index"])
        if label < 0 or label >= len(probs):
            raise ValueError(f"label_index {label} is outside option_probs length {len(probs)}")
        total += sum(
            (float(prob) - (1.0 if idx == label else 0.0)) ** 2
            for idx, prob in enumerate(probs)
        )
    return total / len(rows)


def metrics_for(rows: list[dict]) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot score empty predictions")
    correct = sum(int(r["pred_index"]) == int(r["label_index"]) for r in rows)
    category_correct: dict[str, list[int]] = {}
    for row in rows:
        category = str(row.get("category") or "unknown")
        category_correct.setdefault(category, []).append(
            int(int(row["pred_index"]) == int(row["label_index"]))
        )
    category_accs = [
        sum(values) / len(values)
        for values in category_correct.values()
        if values
    ]
    return {
        "accuracy": 100.0 * correct / len(rows),
        "ece": expected_calibration_error(rows),
        "brier_score": brier_score(rows),
        "macro_category_accuracy": 100.0 * sum(category_accs) / len(category_accs),
        "worst_category_accuracy": 100.0 * min(category_accs),
    }


def method_name(rows: list[dict], manifest_entry: dict | str) -> str:
    if isinstance(manifest_entry, dict):
        for key in ("method", "method_name", "name"):
            value = str(manifest_entry.get(key, "")).strip()
            if value:
                return value
    for key in ("method", "method_name", "name"):
        value = str(rows[0].get(key, "")).strip()
        if value:
            return value
    lam = float(rows[0]["lambda"])
    if lam == 0.0:
        return "qwen25_15b_pt"
    if lam == 1.0:
        return "qwen25_15b_it"
    merge_method = str(rows[0].get("merge_method", "merge"))
    return f"qwen25_15b_{merge_method}_lambda_{lam:.1f}".replace(".", "p")


def row_key(row: dict, fallback_index: int | None = None) -> str:
    question_id = str(row.get("question_id", "")).strip()
    if question_id:
        return f"qid:{question_id}"
    if "example_index" in row:
        return f"idx:{row['example_index']}"
    if fallback_index is not None:
        return f"idx:{fallback_index}"
    raise KeyError("Row has neither question_id nor example_index")


def load_truth(dataset_path: Path) -> dict[str, dict]:
    truth = {}
    for idx, row in enumerate(load_jsonl(dataset_path)):
        key = row_key(row, idx)
        truth[key] = {
            "label_index": int(row["answer_index"]),
            "category": str(row.get("category") or "unknown"),
            "n_options": len(row["options"]),
        }
    return truth


def attach_truth(predictions: list[dict], truth: dict[str, dict]) -> list[dict]:
    scored_rows = []
    for idx, pred in enumerate(predictions):
        key = row_key(pred, idx)
        if key not in truth:
            raise ValueError(f"Prediction row {idx} does not match any dataset example: {key}")
        item = truth[key]
        pred_index = int(pred["pred_index"])
        if pred_index < 0 or pred_index >= item["n_options"]:
            raise ValueError(f"pred_index {pred_index} is outside option count {item['n_options']} for {key}")
        probs = pred.get("option_probs")
        if not isinstance(probs, list) or len(probs) != item["n_options"]:
            raise ValueError(f"option_probs for {key} must contain {item['n_options']} probabilities")
        confidence = pred.get("confidence", probs[pred_index])
        scored = dict(pred)
        scored["label_index"] = item["label_index"]
        scored["category"] = item["category"]
        scored["confidence"] = float(confidence)
        scored["option_probs"] = [float(prob) for prob in probs]
        scored_rows.append(scored)
    return scored_rows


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
        truth = load_truth(Path(manifest["dataset"]))
        for pred_entry in manifest["prediction_files"]:
            pred_file = pred_entry["path"] if isinstance(pred_entry, dict) else pred_entry
            rows = attach_truth(load_jsonl(Path(pred_file)), truth)
            results[method_name(rows, pred_entry)] = metrics_for(rows)

    scores = {"experiments": {manifests[0]["experiment"]: {"results": results}}}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
