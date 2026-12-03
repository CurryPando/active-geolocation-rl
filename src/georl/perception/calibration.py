"""Calibration metrics for cell beliefs (H2, PLAN.md §3 and §7).

- ``true_cell_nll``: -log P(true cell), averaged. Proper scoring rule; the main H2 metric.
- ``ece``: expected calibration error of the top-1 cell (confidence = max prob,
  correct = argmax is the true cell), equal-width bins.
- ``fit_log_scale``: the scalar w that minimises NLL of softmax(w * logits). For a
  single view this is temperature scaling (w = 1/T); for fused beliefs it fits α.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max(axis=axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=axis, keepdims=True))


def true_cell_nll(log_probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Per-row -log P(true cell)."""
    lp = np.asarray(log_probs)
    return -lp[np.arange(len(lp)), np.asarray(labels)]


def ece(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    conf, corr = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    bins = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return float(total)


def reliability(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean confidence, accuracy, count) per bin, for reliability diagrams."""
    conf, corr = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    bins = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    c, a, n = (np.full(n_bins, np.nan) for _ in range(3))
    for b in range(n_bins):
        m = bins == b
        n[b] = m.sum()
        if m.any():
            c[b], a[b] = conf[m].mean(), corr[m].mean()
    return c, a, n


def golden_min(f: Callable[[float], float], lo: float, hi: float, tol: float = 1e-3) -> float:
    """Minimise a unimodal f on [lo, hi]."""
    g = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (a + b) / 2


def fit_log_scale(logits: np.ndarray, labels: np.ndarray, lo: float = 0.05, hi: float = 5.0) -> float:
    """w minimising mean NLL of softmax(w * logits). Searched in log space (NLL is convex in w)."""
    logits, labels = np.asarray(logits, dtype=np.float64), np.asarray(labels)

    def nll(logw: float) -> float:
        return float(true_cell_nll(log_softmax(np.exp(logw) * logits), labels).mean())

    return float(np.exp(golden_min(nll, np.log(lo), np.log(hi))))


__all__ = ["ece", "fit_log_scale", "golden_min", "log_softmax", "reliability", "true_cell_nll"]
