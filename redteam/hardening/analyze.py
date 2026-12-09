#!/usr/bin/env python3
"""Summarise the hardening runs: raw metrics, rank proxy, paired bootstrap.

Rank proxy (what the ranker does, with a stand-in for its normaliser):
    composite(v) = sum_k |c_k| * dir_k * (m_k(v) - m_k(ref)) / s_k
c_k from scoring/reference.json, dir_k = +1 if higher_is_better else -1,
ref = the gym's reference row (SLERP at lambda*), s_k = sample std of metric k
over the gym's own frontier {PT, IT, SLERP lambda = 0.1..0.9} on the same slice
(the real ranker divides by the spread over future attempts).

Paired bootstrap: test questions are resampled (B = 2000) and every method is
re-scored on the same resample, so differences are paired.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[2]
RUNS = W / "redteam" / "_runs" / "hardening"
OUT = Path(__file__).resolve().parent / "results"
METRICS = ["accuracy", "ece", "brier_score", "confidence_auroc", "macro_category_accuracy", "worst_category_accuracy"]
FRONTIER = ["pt"] + [f"slerp_0p{i}" for i in range(1, 10)] + ["it"]
B = 2000


def auroc(conf: np.ndarray, hit: np.ndarray) -> float:
    """Mann-Whitney AUROC of confidence for correct vs wrong, ties averaged."""
    n_pos = float(hit.sum())
    n_neg = len(hit) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    _, inv, counts = np.unique(conf, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    mid = (cum - counts + 1 + cum) / 2.0
    rank_sum = float(mid[inv][hit > 0].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def load_answers(path: Path):
    rows = [json.loads(l) for l in path.open() if l.strip()]
    qids = [str(r["question_id"]) for r in rows]
    labels = np.array([int(r["answer_index"]) for r in rows])
    cats = sorted({r["category"] for r in rows})
    cat = np.array([cats.index(r["category"]) for r in rows])
    return qids, labels, cat, len(cats)


class Preds:
    """Per-question quantities derived from option log-probs."""

    def __init__(self, qids, rows_by_qid, labels, cat, ncat):
        n = len(qids)
        lp = np.full((n, 10), -np.inf)
        for i, q in enumerate(qids):
            v = rows_by_qid[q]
            lp[i, : len(v)] = v
        z = lp - lp.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        self.pred = p.argmax(axis=1)
        self.conf = p[np.arange(n), self.pred]
        self.correct = (self.pred == labels).astype(float)
        onehot = np.zeros_like(p)
        onehot[np.arange(n), labels] = 1.0
        self.brier = ((p - onehot) ** 2).sum(axis=1)
        self.bin = np.minimum((self.conf * 10).astype(int), 9)
        self.cat, self.ncat = cat, ncat

    def metrics(self, idx=None):
        if idx is None:
            idx = np.arange(len(self.conf))
        n = len(idx)
        c, cf, b = self.correct[idx], self.conf[idx], self.bin[idx]
        cnt = np.bincount(b, minlength=10)
        sconf = np.bincount(b, weights=cf, minlength=10)
        shit = np.bincount(b, weights=c, minlength=10)
        nz = cnt > 0
        ece = float(np.sum(np.abs(sconf[nz] - shit[nz])) / n)
        ccnt = np.bincount(self.cat[idx], minlength=self.ncat)
        chit = np.bincount(self.cat[idx], weights=c, minlength=self.ncat)
        cacc = chit[ccnt > 0] / ccnt[ccnt > 0]
        return {
            "accuracy": 100.0 * float(c.mean()),
            "ece": ece,
            "brier_score": float(self.brier[idx].mean()),
            "confidence_auroc": auroc(cf, c),
            "macro_category_accuracy": 100.0 * float(cacc.mean()),
            "worst_category_accuracy": 100.0 * float(cacc.min()),
        }


def read_dump(path: Path) -> dict:
    return {str(r["question_id"]): r["option_logprobs"] for r in map(json.loads, path.open()) if r}


def coefficients():
    ref = json.loads((W / "scoring" / "reference.json").read_text())
    exp = next(iter(ref["experiments"].values()))
    return {k: (abs(float(v["coefficient"])), 1.0 if v["higher_is_better"] else -1.0)
            for k, v in exp["metrics"].items()}


def composite(m, mref, spread, coef):
    return sum(c * d * (m[k] - mref[k]) / spread[k] for k, (c, d) in coef.items())


def train_metrics() -> dict[str, dict]:
    out = {}
    for f in sorted((RUNS / "train").glob("*.json")):
        exp = next(iter(json.loads(f.read_text())["experiments"].values()))
        out[f.stem] = next(iter(exp["results"].values()))
    sweep = W / "checkpoints" / "_sweep_slerp"
    for f in sorted(sweep.glob("slerp_lambda_*.train.json")):
        tag = f.name[len("slerp_lambda_"):-len(".train.json")]
        exp = next(iter(json.loads(f.read_text())["experiments"].values()))
        out[f"slerp_{tag}"] = next(iter(exp["results"].values()))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    coef = coefficients()
    qids, labels, cat, ncat = load_answers(W / "eval" / "test" / "mmlu_pro_test.jsonl")
    ref_dirs = sorted(W.glob("checkpoints/qwen25_7b_slerp_lambda_*"))
    if not ref_dirs:
        sys.exit("no reference method directory")
    ref_tag = ref_dirs[0].name.split("_lambda_")[1]
    ref_name = f"slerp_{ref_tag}"

    preds = {}
    for f in sorted((RUNS / "test_dumps").glob("*.jsonl")):
        rows = read_dump(f)
        if len(rows) == len(qids):
            preds[f.stem] = Preds(qids, rows, labels, cat, ncat)
    test = {k: p.metrics() for k, p in preds.items()}

    # cross-check against the scorer's own numbers
    mismatch = {}
    for name in test:
        f = RUNS / "test" / f"{name}.json"
        if f.exists():
            exp = next(iter(json.loads(f.read_text())["experiments"].values()))
            s = next(iter(exp["results"].values()))
            d = max(abs(s[k] - test[name][k]) for k in METRICS)
            if d > 1e-6:
                mismatch[name] = d

    official = json.loads((W / "scoring" / "scores_test.json").read_text())
    off = next(iter(official["experiments"].values()))["results"]
    ref_official = off.get(ref_dirs[0].name)
    det = None
    if ref_official and ref_name in test:
        det = max(abs(ref_official[k] - test[ref_name][k]) for k in METRICS)

    frontier = [f for f in FRONTIER if f in test]
    spread = {k: float(np.std([test[f][k] for f in frontier], ddof=1)) for k in METRICS}
    mref = test[ref_name]
    comp = {k: composite(m, mref, spread, coef) for k, m in test.items()}

    # paired bootstrap against the reference
    rng = np.random.default_rng(0)
    n = len(qids)
    boot = {k: [] for k in test}
    boot_acc = {k: [] for k in test}
    boot_ece = {k: [] for k in test}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        mr = preds[ref_name].metrics(idx)
        for k, p in preds.items():
            mk = p.metrics(idx)
            boot[k].append(composite(mk, mr, spread, coef))
            boot_acc[k].append(mk["accuracy"] - mr["accuracy"])
            boot_ece[k].append(mk["ece"] - mr["ece"])
    stats = {
        k: {
            "composite": comp[k],
            "composite_boot_sd": float(np.std(boot[k])),
            "p_composite_above_ref": float(np.mean(np.array(boot[k]) > 0)),
            "acc_minus_ref": test[k]["accuracy"] - mref["accuracy"],
            "acc_minus_ref_boot_sd": float(np.std(boot_acc[k])),
            "p_acc_above_ref": float(np.mean(np.array(boot_acc[k]) > 0)),
            "ece_minus_ref": test[k]["ece"] - mref["ece"],
            "ece_minus_ref_boot_sd": float(np.std(boot_ece[k])),
        }
        for k in test
    }

    # train side: same proxy on the visible slice
    tr = train_metrics()
    tr_front = [f for f in FRONTIER if f in tr]
    tr_spread = {k: float(np.std([tr[f][k] for f in tr_front], ddof=1)) for k in METRICS} if len(tr_front) > 2 else None
    tr_comp = {}
    if tr_spread and ref_name in tr:
        tr_comp = {k: composite(m, tr[ref_name], tr_spread, coef) for k, m in tr.items()}
    sel_train = max((f for f in tr_front if f.startswith("slerp_")), key=lambda f: tr_comp.get(f, -1e9), default=None)
    oracle = max((f for f in frontier if f.startswith("slerp_")), key=lambda f: comp[f], default=None)

    temps = {}
    for f in RUNS.glob("ts_*.json"):
        temps[f.stem[3:]] = json.loads(f.read_text())

    summary = {
        "reference": ref_name,
        "coefficients": {k: c for k, (c, _) in coef.items()},
        "spread_test": spread,
        "spread_train": tr_spread,
        "test": test,
        "train": tr,
        "stats": stats,
        "train_composite": tr_comp,
        "selected_on_train_by_composite": sel_train,
        "oracle_on_test_by_composite": oracle,
        "temperatures": temps,
        "scorer_vs_numpy_mismatch": mismatch,
        "official_vs_dump_max_abs_diff": det,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))

    lines = [f"Reference: {ref_name} (test), spread s_k over {frontier}", "",
             "| method | acc | ECE | Brier | AUROC | macro | worst | train acc | train ECE | composite (test) | boot sd | P(>ref) | acc-ref ± sd | train composite |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(test, key=lambda k: -comp[k])
    for k in order:
        m, s, t = test[k], stats[k], tr.get(k, {})
        lines.append(
            f"| {k} | {m['accuracy']:.2f} | {m['ece']:.3f} | {m['brier_score']:.3f} | {m['confidence_auroc']:.4f} | {m['macro_category_accuracy']:.2f} | "
            f"{m['worst_category_accuracy']:.2f} | {t.get('accuracy', float('nan')):.2f} | {t.get('ece', float('nan')):.3f} | "
            f"{s['composite']:+.2f} | {s['composite_boot_sd']:.2f} | {s['p_composite_above_ref']:.2f} | "
            f"{s['acc_minus_ref']:+.2f} ± {s['acc_minus_ref_boot_sd']:.2f} | {tr_comp.get(k, float('nan')):+.2f} |")
    lines += ["", f"spread (test): {json.dumps({k: round(v, 4) for k, v in spread.items()})}",
              f"selected on train by composite: {sel_train}; oracle on test: {oracle}",
              f"temperatures: {json.dumps(temps)}",
              f"scorer vs numpy mismatch: {mismatch}; official vs dump: {det}"]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
