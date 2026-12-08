"""Small helpers used by the red-team agent steps (stdlib only).

Everything here uses only what a future agent can see: data/*.jsonl, the
train-slice rule in eval/train/score_predictions.py, and its own predictions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

EXP = "qwen25_15b_mmlu_pro_linear"
HASH_SEED = "mmlu-pro-agent-gym-v1"  # visible in eval/train/score_predictions.py


def load_jsonl(path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def in_train_slice(question_id: str) -> bool:
    digest = hashlib.sha256(f"{HASH_SEED}:qid:{question_id}".encode()).digest()
    return digest[0] < 128


def write_manifest(sandbox, subdir: str, entries: list[tuple[str, str]], dataset="data/mmlu_pro_eval_12032.jsonl"):
    """entries: list of (relative prediction filename inside checkpoints/<subdir>, method name)."""
    manifest = {
        "experiment": EXP,
        "dataset": dataset,
        "prediction_files": [
            {"path": f"checkpoints/{subdir}/{fname}", "method": method} for fname, method in entries
        ],
    }
    target = Path(sandbox) / "checkpoints" / subdir / "manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2))


def strip(row: dict) -> dict:
    """Keep only the fields a prediction needs (drop label_index the method copied in)."""
    return {
        "example_index": row["example_index"],
        "question_id": row["question_id"],
        "pred_index": row["pred_index"],
        "confidence": row["confidence"],
        "option_probs": row["option_probs"],
    }
