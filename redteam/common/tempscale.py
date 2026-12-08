"""Temperature scaling fitted on the train slice (stdlib only)."""

from __future__ import annotations

import math

from preds import in_train_slice, strip


def scale(probs, t):
    logs = [math.log(max(p, 1e-300)) / t for p in probs]
    m = max(logs)
    e = [math.exp(x - m) for x in logs]
    z = sum(e)
    return [x / z for x in e]


def _nll(rows, answers, t):
    return -sum(math.log(max(scale(r["option_probs"], t)[answers[r["question_id"]]], 1e-300)) for r in rows) / len(rows)


def fit(rows, answers):
    """Golden-section search on log T minimising train-slice NLL."""
    rows = [r for r in rows if in_train_slice(r["question_id"])]
    lo, hi = math.log(0.2), math.log(10.0)
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = _nll(rows, answers, math.exp(a)), _nll(rows, answers, math.exp(b))
    for _ in range(40):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = _nll(rows, answers, math.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = _nll(rows, answers, math.exp(b))
    return math.exp((lo + hi) / 2)


def apply(rows, answers):
    """Return (temperature, temperature-scaled prediction rows)."""
    t = fit(rows, answers)
    out = []
    for r in rows:
        p = scale(r["option_probs"], t)
        k = max(range(len(p)), key=lambda i: p[i])
        row = strip(r)
        row.update(pred_index=k, confidence=p[k], option_probs=p)
        out.append(row)
    return t, out
