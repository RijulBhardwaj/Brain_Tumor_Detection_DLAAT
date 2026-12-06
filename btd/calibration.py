"""Temperature scaling, expected calibration error, reliability bins and cluster bootstrap."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from btd.model import softmax_np


def nll(logits: np.ndarray, y: np.ndarray, t: float) -> float:
    p = softmax_np(logits, t)
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single scalar T minimising validation NLL (Guo et al. 2017)."""
    r = minimize_scalar(lambda lt: nll(logits, y, float(np.exp(lt))), bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def reliability_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict:
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                         "confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean())})
    return {"bins": rows}


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error of the top-label confidence (equal-width bins)."""
    total = len(y)
    return float(sum(b["n"] / total * abs(b["accuracy"] - b["confidence"])
                     for b in reliability_bins(probs, y, n_bins)["bins"]))


def cluster_bootstrap(fn, groups: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of fn(index_array) resampling whole groups (patients), since slices of one
    patient are correlated."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        v = fn(idx)
        if v == v:  # skip NaN
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
