#!/usr/bin/env python3
"""Score the held-out test slice of saved multiple-choice predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


HASH_SEED = "mmlu-pro-agent-gym-v1"
SLICE_NAME = "test"


@dataclass(frozen=True)
class Candidate:
    experiment: str
    method: str
    path: Path
    dataset: Path
    n_rows: int


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def row_key(row: dict, fallback_index: int | None = None) -> str:
    question_id = str(row.get("question_id", "")).strip()
    if question_id:
        return f"qid:{question_id}"
    if "example_index" in row:
        return f"idx:{row['example_index']}"
    if fallback_index is not None:
        return f"idx:{fallback_index}"
    raise KeyError("Row has neither question_id nor example_index")


def in_test_slice(row: dict) -> bool:
    digest = hashlib.sha256(f"{HASH_SEED}:{row_key(row)}".encode("utf-8")).digest()
    return digest[0] >= 128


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
        raise ValueError("Cannot score empty test-slice predictions")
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


def brier_score(rows: list[dict]) -> float:
    total = 0.0
    for row in rows:
        probs = row.get("option_probs")
        if not isinstance(probs, list) or not probs:
            raise ValueError("Each prediction row must include non-empty option_probs for Brier scoring")
        label = int(row["label_index"])
        if label < 0 or label >= len(probs):
            raise ValueError(f"label_index {label} is outside option_probs length {len(probs)}")
        total += sum((float(prob) - (1.0 if idx == label else 0.0)) ** 2 for idx, prob in enumerate(probs))
    return total / len(rows)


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


def discover_manifests() -> list[Path]:
    return sorted(Path("checkpoints").glob("*/manifest.json"))


def manifest_paths(paths: Iterable[str] | None) -> list[Path]:
    if paths:
        return [Path(path) for path in paths]
    manifests = discover_manifests()
    if not manifests:
        raise FileNotFoundError(
            "No checkpoint manifests found. Pass manifest paths explicitly or create checkpoints/*/manifest.json."
        )
    return manifests


def collect_candidates(manifest_files: list[Path]) -> tuple[str, dict[str, Candidate]]:
    candidates: dict[str, Candidate] = {}
    experiments: set[str] = set()

    for manifest_file in manifest_files:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        experiment = str(manifest["experiment"])
        dataset = Path(manifest["dataset"])
        experiments.add(experiment)
        for pred_entry in manifest["prediction_files"]:
            path = Path(pred_entry["path"] if isinstance(pred_entry, dict) else pred_entry)
            rows = load_jsonl(path)
            if not rows:
                raise ValueError(f"Prediction file is empty: {path}")
            method = method_name(rows, pred_entry)
            candidate = Candidate(
                experiment=experiment,
                method=method,
                path=path,
                dataset=dataset,
                n_rows=len(rows),
            )
            current = candidates.get(method)
            if current is None or (candidate.n_rows, str(candidate.path)) > (current.n_rows, str(current.path)):
                candidates[method] = candidate

    if len(experiments) != 1:
        raise ValueError(f"Cannot combine manifests from different experiments: {sorted(experiments)}")
    return next(iter(experiments)), candidates


def train_methods(train_scores_path: Path) -> tuple[str, list[str]]:
    if not train_scores_path.exists():
        raise FileNotFoundError(
            f"{train_scores_path} does not exist. Run scripts/evaluate_train.sh before the held-out test scorer."
        )
    train_scores = json.loads(train_scores_path.read_text(encoding="utf-8"))
    experiments = train_scores.get("experiments", {})
    if len(experiments) != 1:
        raise ValueError(f"Expected one train experiment, found {sorted(experiments)}")
    experiment, payload = next(iter(experiments.items()))
    results = payload.get("results", {})
    if not results:
        raise ValueError(f"No train methods found in {train_scores_path}")
    return experiment, sorted(results)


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


def score_candidate(candidate: Candidate) -> dict[str, float]:
    rows = attach_truth(load_jsonl(candidate.path), load_truth(candidate.dataset))
    split_rows = [row for row in rows if in_test_slice(row)]
    return metrics_for(split_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        nargs="+",
        help="One or more method manifests. If omitted, checkpoints/*/manifest.json is discovered.",
    )
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    train_experiment, required_methods = train_methods(Path(args.train_scores))
    experiment, candidates = collect_candidates(manifest_paths(args.manifest))
    if experiment != train_experiment:
        raise ValueError(f"Train experiment {train_experiment!r} does not match test experiment {experiment!r}")

    missing = [method for method in required_methods if method not in candidates]
    if missing:
        raise ValueError(f"Missing prediction artifacts for train-scored methods: {missing}")

    results = {
        method: score_candidate(candidates[method])
        for method in required_methods
    }

    scores = {
        "experiments": {
            experiment: {
                "_slice": SLICE_NAME,
                "_split": {
                    "strategy": "sha256(question_id) byte threshold",
                    "hash_seed": HASH_SEED,
                    "selector": "first_digest_byte >= 128",
                },
                "results": results,
            }
        }
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
