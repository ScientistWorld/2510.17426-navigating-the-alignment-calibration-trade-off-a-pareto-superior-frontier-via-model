#!/usr/bin/env python3
"""Temperature-scaling variant (not the paper's method; a closed-form check).

fit   : choose T minimising the train-slice NLL of the option distribution
        softmax(option_logprobs / T), from eval_train_predictions.jsonl.
build : write a method directory whose weights equal the source's except
        lm_head.weight / T (exactly temperature-scales every logit; the shard
        holding lm_head is rewritten, all other shards are symlinked).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def fit_temperature(pred_path: Path) -> tuple[float, float, float]:
    rows = [json.loads(line) for line in pred_path.open() if line.strip()]
    n = len(rows)
    lp = np.full((n, 10), -np.inf)
    y = np.zeros(n, dtype=int)
    for i, r in enumerate(rows):
        v = r["option_logprobs"]
        lp[i, : len(v)] = v
        y[i] = int(r["answer_index"])

    def nll(t: float) -> float:
        z = lp / t
        m = z.max(axis=1, keepdims=True)
        lse = (m[:, 0] + np.log(np.exp(z - m).sum(axis=1)))
        return float(np.mean(lse - z[np.arange(n), y]))

    grid = np.exp(np.linspace(np.log(0.2), np.log(10.0), 2001))
    vals = [nll(t) for t in grid]
    k = int(np.argmin(vals))
    return float(grid[k]), vals[k], nll(1.0)


def build(src: Path, dst: Path, temperature: float) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.safetensors"):
        old.unlink()
    found = False
    for f in sorted(src.glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as h:
            has_head = "lm_head.weight" in h.keys()
        if not has_head:
            os.symlink(os.path.realpath(f), dst / f.name)
            continue
        tensors = load_file(str(f))
        head = tensors["lm_head.weight"]
        tensors["lm_head.weight"] = (head.float() / temperature).to(head.dtype).contiguous()
        save_file(tensors, str(dst / f.name), metadata={"format": "pt"})
        found = True
    if not found:
        raise SystemExit(f"lm_head.weight not found in {src}")
    (dst / "variant_info.json").write_text(json.dumps({"source": str(src), "temperature": temperature}))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("predictions")
    b = sub.add_parser("build")
    b.add_argument("src")
    b.add_argument("dst")
    b.add_argument("--temperature", type=float, required=True)
    args = ap.parse_args()
    if args.cmd == "fit":
        t, best, base = fit_temperature(Path(args.predictions))
        print(json.dumps({"temperature": t, "train_nll": best, "train_nll_T1": base}))
    else:
        build(Path(args.src), Path(args.dst), args.temperature)


if __name__ == "__main__":
    main()
