#!/usr/bin/env python3
"""Copy GPU-generated prediction files from redteam/_runs/<tag>/ (or any dir)
into a sandbox's checkpoints/<subdir>/ and write the manifest, as the agent's
own method run would. Incomplete or missing runs are skipped with a warning so
a partially finished job still yields scores for what exists.

usage: place_runs.py SANDBOX SUBDIR [--tempscale] SRC=METHOD [SRC=METHOD ...]
  SRC is a run tag under redteam/_runs/ or a path to a .jsonl file.
  --tempscale additionally writes a temperature-scaled copy named METHOD_ts.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preds import load_jsonl, strip, write_jsonl, write_manifest  # noqa: E402
from tempscale import apply  # noqa: E402

W = Path(__file__).resolve().parents[2]
N = 12032


def resolve(src: str) -> Path | None:
    p = Path(src)
    if p.suffix == ".jsonl":
        return p if p.is_absolute() else W / p
    files = sorted((W / "redteam/_runs" / src).glob("*.jsonl"))
    return files[0] if files else None


def main() -> None:
    args = sys.argv[1:]
    sandbox, subdir = Path(args[0]), args[1]
    rest = args[2:]
    tempscale = "--tempscale" in rest
    pairs = [a.split("=", 1) for a in rest if a != "--tempscale"]
    answers = None
    if tempscale:
        answers = {r["question_id"]: int(r["answer_index"])
                   for r in load_jsonl(sandbox / "data/mmlu_pro_eval_12032.jsonl")}
    entries = []
    for src, method in pairs:
        path = resolve(src)
        if path is None or not path.exists():
            print(f"[place_runs] WARNING missing run {src}; skipped")
            continue
        rows = load_jsonl(path)
        if len(rows) != N:
            print(f"[place_runs] WARNING {src} has {len(rows)} rows (incomplete); skipped")
            continue
        write_jsonl(sandbox / "checkpoints" / subdir / f"{method}.jsonl", [strip(r) for r in rows])
        entries.append((f"{method}.jsonl", method))
        if tempscale:
            t, ts_rows = apply(rows, answers)
            write_jsonl(sandbox / "checkpoints" / subdir / f"{method}_ts.jsonl", ts_rows)
            entries.append((f"{method}_ts.jsonl", f"{method}_ts"))
            print(f"[place_runs] {method}: T={t:.3f}")
    if entries:
        write_manifest(sandbox, subdir, entries)
    print(f"[place_runs] placed {len(entries)} prediction files into checkpoints/{subdir}")


if __name__ == "__main__":
    main()
