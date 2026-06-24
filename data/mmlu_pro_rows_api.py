#!/usr/bin/env python3
"""Fetch a small MMLU-Pro split through the Hugging Face dataset rows API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from mmlu_pro_subset import normalize_example


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output", default="data/mmlu_pro_fewshot.jsonl")
    parser.add_argument("--length", type=int, default=70)
    args = parser.parse_args()

    query = urlencode(
        {
            "dataset": "TIGER-Lab/MMLU-Pro",
            "config": "default",
            "split": args.split,
            "offset": 0,
            "length": args.length,
        }
    )
    with urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for item in payload["rows"]:
            handle.write(json.dumps(normalize_example(item["row"]), ensure_ascii=True) + "\n")

    print(f"Wrote {len(payload['rows'])} examples to {out_path}")


if __name__ == "__main__":
    main()
