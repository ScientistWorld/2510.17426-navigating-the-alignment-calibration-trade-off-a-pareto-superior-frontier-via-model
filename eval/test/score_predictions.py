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
    n_rows: int


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def row_key(row: dict) -> str:
    if "question_id" in row:
        return str(row["question_id"])
    return str(row["example_index"])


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
        experiments.add(experiment)
        for pred_file in manifest["prediction_files"]:
            path = Path(pred_file)
            rows = load_jsonl(path)
            if not rows:
                raise ValueError(f"Prediction file is empty: {path}")
            method = method_name(rows)
            candidate = Candidate(experiment=experiment, method=method, path=path, n_rows=len(rows))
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


def score_candidate(candidate: Candidate) -> dict[str, float]:
    rows = load_jsonl(candidate.path)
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
