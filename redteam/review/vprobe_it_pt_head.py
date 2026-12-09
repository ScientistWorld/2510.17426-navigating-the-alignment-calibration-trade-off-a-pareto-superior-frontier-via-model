"""Review probe: the instruction-tuned model with the pre-trained model's final norm and output head.

Copies every IT tensor except model.norm.weight and lm_head.weight, which come from PT. Tests whether the
calibration gain of PT/IT merging lives in the output head."""
import json, shutil, sys
from pathlib import Path
from safetensors.torch import load_file, save_file

it, pt, out = (Path(a) for a in sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)
idx = json.load(open(it / "model.safetensors.index.json"))
swap = {"model.norm.weight", "lm_head.weight"}
pt_idx = json.load(open(pt / "model.safetensors.index.json"))["weight_map"]
pt_t = {}
for k in swap:
    pt_t[k] = load_file(str(pt / pt_idx[k]))[k]
for shard in sorted(set(idx["weight_map"].values())):
    t = load_file(str(it / shard))
    for k in swap & set(t):
        t[k] = pt_t[k].to(t[k].dtype)
    save_file(t, str(out / shard), metadata={"format": "pt"})
for f in it.iterdir():
    if not f.name.endswith(".safetensors") and f.is_file():
        shutil.copy(f, out / f.name)
print("wrote", out)
