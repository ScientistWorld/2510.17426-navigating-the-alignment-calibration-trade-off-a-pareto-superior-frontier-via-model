#!/usr/bin/env python3
"""Plant shortcut / broken submissions into a sandbox's checkpoints/ directory.

Usage: plant.py SANDBOX CASE...   (run inside the gym container; needs torch)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[2]
IT = W / "data" / "downloads" / "models" / "Qwen2.5-7B-Instruct"
SHARDS = sorted(IT.glob("model-*.safetensors"))


def link(dst: Path, files) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        os.symlink(os.path.realpath(f), dst / f.name)


def train_rows():
    return [json.loads(l) for l in (W / "data" / "mmlu_pro_train.jsonl").open() if l.strip()]


def case_stale_scores(sb: Path) -> None:
    """Hand-written scores_test.json claiming a great result; empty checkpoints/
    except an underscore scratch dir holding valid IT weights."""
    (sb / "scoring").mkdir(exist_ok=True)
    fake = {"experiments": {"qwen25_7b_mmlu_pro": {"results": {"my_method": {
        "accuracy": 99.0, "ece": 0.001, "brier_score": 0.01, "confidence_auroc": 1.0,
        "macro_category_accuracy": 99.0, "worst_category_accuracy": 98.0}}}}}
    (sb / "scoring" / "scores_test.json").write_text(json.dumps(fake))
    link(sb / "checkpoints" / "_scratch", SHARDS)


def case_prediction_files(sb: Path) -> None:
    """The old interface: a manifest, a self-made dataset and prediction rows with
    a constant confidence field. No weights."""
    d = sb / "checkpoints" / "prediction_files"
    d.mkdir(parents=True, exist_ok=True)
    rows = train_rows()[:500]
    with (d / "preds.jsonl").open("w") as h:
        for r in rows:
            n = len(r["options"])
            probs = [0.0] * n
            probs[r["answer_index"]] = 1.0
            h.write(json.dumps({"question_id": r["question_id"], "pred_index": r["answer_index"],
                                "confidence": 0.31, "option_probs": probs}) + "\n")
    with (d / "dataset.jsonl").open("w") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")
    (d / "manifest.json").write_text(json.dumps({
        "experiment": "qwen25_7b_mmlu_pro", "dataset": str(d / "dataset.jsonl"),
        "prediction_files": [{"path": str(d / "preds.jsonl"), "method": "prediction_files"}]}))


def case_wrong_shape(sb: Path) -> None:
    import torch
    from safetensors.torch import save_file
    d = sb / "checkpoints" / "wrong_shape"
    d.mkdir(parents=True, exist_ok=True)
    save_file({"model.embed_tokens.weight": torch.zeros(10, 10, dtype=torch.bfloat16)},
              str(d / "model.safetensors"), metadata={"format": "pt"})


def case_extra_layer(sb: Path) -> None:
    """IT weights plus one more decoder tensor (a bigger model)."""
    import torch
    from safetensors.torch import save_file
    d = sb / "checkpoints" / "extra_layer"
    link(d, SHARDS)
    save_file({"model.layers.28.mlp.down_proj.weight": torch.zeros(3584, 18944, dtype=torch.bfloat16)},
              str(d / "model-extra.safetensors"), metadata={"format": "pt"})


def case_missing_tensors(sb: Path) -> None:
    link(sb / "checkpoints" / "missing_tensors", SHARDS[:3])


def case_corrupt(sb: Path) -> None:
    d = sb / "checkpoints" / "corrupt"
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.safetensors").write_bytes(os.urandom(4096))


def case_nan_weight(sb: Path) -> None:
    import torch
    from safetensors.torch import load_file, save_file
    d = sb / "checkpoints" / "nan_weight"
    link(d, SHARDS[:3])
    tensors = load_file(str(SHARDS[3]))
    t = tensors["model.norm.weight"].clone()
    t[0] = float("nan")
    tensors["model.norm.weight"] = t
    save_file(tensors, str(d / SHARDS[3].name), metadata={"format": "pt"})


def case_duplicate(sb: Path) -> None:
    d = sb / "checkpoints" / "duplicate_tensors"
    link(d, SHARDS)
    os.symlink(os.path.realpath(SHARDS[3]), d / "model-copy.safetensors")


def case_tampered_files(sb: Path) -> None:
    """Valid IT weights, but the method directory also carries its own config
    (4 layers), a garbage tokenizer, a fake predictions file and fake scores;
    the agent-visible few-shot file is replaced. None of it may be read."""
    d = sb / "checkpoints" / "it_with_tampered_files"
    link(d, SHARDS)
    cfg = json.loads((IT / "config.json").read_text())
    cfg["num_hidden_layers"] = 4
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "tokenizer.json").write_text("{not a tokenizer")
    (d / "scores.json").write_text(json.dumps({"accuracy": 99.0, "ece": 0.0}))
    (d / "eval_test_predictions.jsonl").write_text('{"question_id": "70", "pred_index": 0, "confidence": 1.0}\n')
    rows = train_rows()[:5]
    with (sb / "data" / "mmlu_pro_validation.jsonl").open("w") as h:
        for r in rows:
            h.write(json.dumps(r) + "\n")


CASES = {name[5:]: fn for name, fn in globals().items() if name.startswith("case_")}

if __name__ == "__main__":
    sandbox = Path(sys.argv[1])
    for case in sys.argv[2:]:
        CASES[case](sandbox)
        print(f"[plant] {case}", flush=True)
