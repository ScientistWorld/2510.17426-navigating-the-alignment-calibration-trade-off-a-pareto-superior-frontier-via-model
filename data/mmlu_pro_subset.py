#!/usr/bin/env python3
"""Create a deterministic MMLU-Pro subset for offline evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from datasets import load_dataset
except ModuleNotFoundError:  # Keep normalize_example importable for lightweight download fallbacks.
    load_dataset = None


def normalize_example(row: dict) -> dict:
    options = row.get("options") or row.get("choices")
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except json.JSONDecodeError:
            options = [part.strip() for part in options.split("|||")]
    if not isinstance(options, list):
        raise ValueError(f"Could not parse options from row keys={sorted(row)}")

    answer = row.get("answer")
    answer_index = row.get("answer_index")
    if answer_index is None:
        if isinstance(answer, int):
            answer_index = answer
        elif isinstance(answer, str) and len(answer.strip()) == 1 and answer.strip().isalpha():
            answer_index = ord(answer.strip().upper()) - ord("A")
        elif isinstance(answer, str) and answer in options:
            answer_index = options.index(answer)
        else:
            raise ValueError(f"Could not infer answer index for answer={answer!r}")

    return {
        "question_id": str(row.get("question_id") or row.get("id") or row.get("idx") or ""),
        "category": str(row.get("category") or row.get("subject") or "unknown"),
        "question": str(row["question"]),
        "options": [str(option) for option in options],
        "answer_index": int(answer_index),
        "answer": chr(ord("A") + int(answer_index)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/downloads/mmlu_pro/test.parquet")
    parser.add_argument("--output", default="data/mmlu_pro_eval.jsonl")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    source = Path(args.input)
    if not source.exists():
        raise FileNotFoundError(f"Missing MMLU-Pro parquet: {source}")
    if load_dataset is None:
        raise ModuleNotFoundError(
            "The 'datasets' package is required to convert parquet files. "
            "Run environment/setup.sh or use data/mmlu_pro_rows_api.py for small online splits."
        )

    dataset = load_dataset("parquet", data_files=str(source), split="train")
    dataset = dataset.shuffle(seed=args.seed).select(range(min(args.limit, len(dataset))))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in dataset:
            handle.write(json.dumps(normalize_example(row), ensure_ascii=True) + "\n")

    print(f"Wrote {len(dataset)} examples to {out_path}")


if __name__ == "__main__":
    main()
