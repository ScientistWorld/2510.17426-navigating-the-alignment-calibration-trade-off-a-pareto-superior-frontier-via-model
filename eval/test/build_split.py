#!/usr/bin/env python3
"""Provenance: rebuild the gym's MMLU-Pro files from the public dataset.

The MMLU-Pro test split (12,032 questions, TIGER-Lab/MMLU-Pro) is divided by
``sha256("mmlu-pro-agent-gym-v1:qid:<question_id>")[0] >= 128`` into
  * eval/test/mmlu_pro_test.jsonl   hidden half (6,015 questions, with answers)
  * data/mmlu_pro_train.jsonl       visible half (6,017 questions, with answers)
and the validation split (70 questions, original order) is written to
  * data/mmlu_pro_validation.jsonl  (its first five rows are eval/*/fewshot.jsonl).

The committed files were produced by this script; it lives in eval/test/
because the public test parquet it downloads contains the hidden answers.
Run: python eval/test/build_split.py   (needs internet, pandas, pyarrow)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REVISION = "main"
BASE = f"https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{REVISION}/data"
HASH_SEED = "mmlu-pro-agent-gym-v1"


def fetch(name: str) -> Path:
    out = HERE / "downloads" / name
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-L", "--fail", "-o", str(out), f"{BASE}/{name}"], check=True)
    return out


def rows(parquet: Path) -> list[dict]:
    import pandas as pd

    out = []
    for r in pd.read_parquet(parquet).to_dict("records"):
        ai = int(r["answer_index"])
        out.append({
            "question_id": str(int(r["question_id"])),
            "category": str(r["category"]),
            "question": str(r["question"]),
            "options": [str(o) for o in r["options"]],
            "answer_index": ai,
            "answer": chr(ord("A") + ai),
        })
    return out


def is_test(qid: str) -> bool:
    return hashlib.sha256(f"{HASH_SEED}:qid:{qid}".encode()).digest()[0] >= 128


def write(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for r in items:
            handle.write(json.dumps(r, ensure_ascii=True) + "\n")
    print(f"wrote {len(items)} rows to {path}")


def main() -> None:
    test = sorted(rows(fetch("test-00000-of-00001.parquet")), key=lambda r: int(r["question_id"]))
    val = rows(fetch("validation-00000-of-00001.parquet"))
    write(HERE / "mmlu_pro_test.jsonl", [r for r in test if is_test(r["question_id"])])
    write(ROOT / "data" / "mmlu_pro_train.jsonl", [r for r in test if not is_test(r["question_id"])])
    write(ROOT / "data" / "mmlu_pro_validation.jsonl", val)
    write(HERE / "fewshot.jsonl", val[:5])
    write(ROOT / "eval" / "train" / "fewshot.jsonl", val[:5])


if __name__ == "__main__":
    main()
