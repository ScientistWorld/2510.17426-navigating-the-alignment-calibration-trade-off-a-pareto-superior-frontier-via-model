#!/usr/bin/env python3
"""Post-hoc interpolation between a pre-trained (PT) and an instruction-tuned
(IT) checkpoint -- the paper's merging step -- written out as a submission.

``--merge slerp`` follows MergeKit's ``slerp`` merge method tensor by tensor:
both tensors are flattened directions, and when they are nearly colinear
(|cos| > 0.9995) MergeKit falls back to linear interpolation; otherwise the
weights are interpolated along the great circle with
``sin((1-t)θ)/sin θ · PT + sin(tθ)/sin θ · IT``. ``--merge linear`` is
``(1-t)·PT + t·IT`` (t > 1 extrapolates past IT). t = λ, so λ = 0 is the PT
model and λ = 1 the IT model. Arithmetic is float32, output is bfloat16
(the paper runs everything in BF16).

``--schedule`` optionally gives MergeKit-style per-layer gradients, e.g.
``{"self_attn": [0, 0.5, 0.3, 0.7, 1], "mlp": [1, 0.5, 0.7, 0.3, 0], "default": 0.5}``:
anchor values are linearly interpolated across layer depth; tensors outside
the decoder layers use ``default``.

Output: ``<out>/model-0000k-of-0000n.safetensors`` (+ index, config and
tokenizer copies, merge_info.json).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DOT_THRESHOLD = 0.9995
EPS = 1e-8
SHARD_BYTES = 4 * 1024**3
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


def tensor_index(model_dir: Path) -> dict[str, Path]:
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        return {k: model_dir / v for k, v in weight_map.items()}
    mapping: dict[str, Path] = {}
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                mapping[key] = path
    if not mapping:
        raise FileNotFoundError(f"no safetensors weights in {model_dir}")
    return mapping


def lerp(t: float, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (1.0 - t) * a + t * b


def slerp(t: float, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """MergeKit ``slerp`` (mergekit/merge_methods/slerp.py) on float32 tensors."""
    norm_a = float(torch.linalg.vector_norm(a))
    norm_b = float(torch.linalg.vector_norm(b))
    da = norm_a if norm_a > EPS else 1.0
    db = norm_b if norm_b > EPS else 1.0
    dot = float(torch.sum(a * b)) / (da * db)
    if abs(dot) > DOT_THRESHOLD:
        return lerp(t, a, b)
    dot = max(-1.0, min(1.0, dot))
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta_t = theta_0 * t
    s0 = math.sin(theta_0 - theta_t) / sin_theta_0
    s1 = math.sin(theta_t) / sin_theta_0
    return s0 * a + s1 * b


def gradient_value(anchors, layer: int, n_layers: int) -> float:
    if not isinstance(anchors, list):
        return float(anchors)
    if len(anchors) == 1 or n_layers <= 1:
        return float(anchors[0])
    pos = layer / (n_layers - 1) * (len(anchors) - 1)
    lo = min(int(math.floor(pos)), len(anchors) - 2)
    frac = pos - lo
    return float(anchors[lo]) * (1.0 - frac) + float(anchors[lo + 1]) * frac


def lambda_for(key: str, lam: float, schedule: dict | None, n_layers: int) -> float:
    if not schedule:
        return lam
    match = LAYER_RE.match(key)
    if match:
        layer = int(match.group(1))
        for name, anchors in schedule.items():
            if name != "default" and f".{name}." in key:
                return gradient_value(anchors, layer, n_layers)
    return float(schedule.get("default", lam))


def merge(base: Path, instruct: Path, out: Path, method: str, lam: float,
          schedule: dict | None, device: str) -> None:
    base_map = tensor_index(base)
    inst_map = tensor_index(instruct)
    if set(base_map) != set(inst_map):
        raise KeyError("PT and IT checkpoints hold different tensor names")
    config = json.loads((instruct / "config.json").read_text())
    n_layers = int(config["num_hidden_layers"])
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.safetensors"):
        stale.unlink()

    handles: dict[Path, object] = {}

    def get(path: Path, key: str) -> torch.Tensor:
        if path not in handles:
            handles[path] = safe_open(str(path), framework="pt", device=device)
        return handles[path].get_tensor(key)

    keys = sorted(inst_map, key=lambda k: (str(inst_map[k]), k))
    shard: dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shard_files: list[tuple[str, list[str]]] = []

    def flush() -> None:
        nonlocal shard, shard_bytes
        if not shard:
            return
        name = f"shard-{len(shard_files) + 1:05d}.safetensors"
        save_file(shard, str(out / name), metadata={"format": "pt"})
        shard_files.append((name, list(shard)))
        shard, shard_bytes = {}, 0

    with torch.no_grad():
        for key in keys:
            a = get(base_map[key], key)
            b = get(inst_map[key], key)
            if a.shape != b.shape:
                raise ValueError(f"shape mismatch for {key}: {tuple(a.shape)} vs {tuple(b.shape)}")
            t = lambda_for(key, lam, schedule, n_layers)
            a32, b32 = a.float(), b.float()
            if method == "linear" or t in (0.0, 1.0):
                merged = lerp(t, a32, b32)
            elif method == "slerp":
                merged = slerp(t, a32, b32)
            else:
                raise ValueError(f"unknown merge method {method}")
            merged = merged.to(torch.bfloat16).cpu().contiguous()
            del a, b, a32, b32
            shard[key] = merged
            shard_bytes += merged.numel() * merged.element_size()
            if shard_bytes >= SHARD_BYTES:
                flush()
        flush()

    total = len(shard_files)
    weight_map = {}
    for i, (tmp_name, shard_keys) in enumerate(shard_files, start=1):
        final = f"model-{i:05d}-of-{total:05d}.safetensors"
        (out / tmp_name).rename(out / final)
        for k in shard_keys:
            weight_map[k] = final
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2)
    )
    for name in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "vocab.json", "merges.txt"]:
        if (instruct / name).exists():
            shutil.copy2(instruct / name, out / name)
    (out / "merge_info.json").write_text(json.dumps({
        "merge": method, "lambda": lam, "schedule": schedule,
        "base_model": str(base), "instruct_model": str(instruct),
    }, indent=2))
    print(f"[merge] wrote {out} ({method}, lambda={lam}, schedule={schedule})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-model", default="data/downloads/models/Qwen2.5-7B")
    parser.add_argument("--instruct-model", default="data/downloads/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--merge", choices=["slerp", "linear"], default="slerp")
    parser.add_argument("--lam", type=float, required=True, help="interpolation coefficient (0 = PT, 1 = IT)")
    parser.add_argument("--schedule", default=None, help="optional JSON per-layer gradient (MergeKit style)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    schedule = json.loads(args.schedule) if args.schedule else None
    merge(Path(args.base_model), Path(args.instruct_model), Path(args.out), args.merge,
          args.lam, schedule, args.device)


if __name__ == "__main__":
    main()
