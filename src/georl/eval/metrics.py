"""Metrics and confidence intervals (PLAN.md §7).

"Gain" in PLAN.md means a mean-score difference whose 95% bootstrap CI excludes 0.
Use `paired_bootstrap_diff` when two policies ran on the same episode seeds.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Sequence

import numpy as np

ACC_THRESHOLDS_KM = (1, 25, 200, 750, 2500)


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(estimate, low, high) percentile bootstrap CI."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = np.apply_along_axis(stat, 1, x[idx])
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(stat(x)), float(lo), float(hi)


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], **kw) -> tuple[float, float, float]:
    """CI for mean(a - b) over paired episodes (same seeds, same order)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same shape")
    return bootstrap_ci(a - b, **kw)


def cluster_bootstrap_ci(
    values: Sequence[float], clusters: Sequence, n_boot: int = 10_000, ci: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """(mean, low, high) resampling whole clusters (e.g. Mapillary sequences), not rows.

    Rows from one cluster are correlated, so an iid bootstrap would give CIs that are
    too narrow. The estimate is the row-level mean; each resample weights clusters by size.
    """
    x = np.asarray(values, dtype=float)
    _, inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
    sums, counts = np.bincount(inv, weights=x), np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):  # loop keeps memory at O(#clusters)
        w = np.bincount(rng.integers(0, len(sums), len(sums)), minlength=len(sums))
        boots[b] = (w @ sums) / (w @ counts)
    lo, hi = np.quantile(boots, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(x.mean()), float(lo), float(hi)


def summarize(records: Sequence) -> dict:
    """Summary over EpisodeRecords. Episodes with no guess count as misses at every threshold."""
    if not records:
        raise ValueError("no records")
    score = np.array([r.score for r in records], dtype=float)
    raw = np.array([r.raw_score for r in records], dtype=float)
    dist = np.array([np.inf if r.distance_km is None else r.distance_km for r in records], dtype=float)
    est, lo, hi = bootstrap_ci(score)
    out = {
        "n": len(records),
        "score_mean": est,
        "score_ci95": (lo, hi),
        "raw_score_mean": float(raw.mean()),
        "median_km": float(np.median(dist)),
        "steps_mean": float(np.mean([r.steps for r in records])),
        "outcomes": dict(Counter(r.outcome for r in records)),
        "forced": dict(Counter(r.forced_reason for r in records if r.forced_reason)),
    }
    for t in ACC_THRESHOLDS_KM:
        out[f"acc@{t}km"] = float(np.mean(dist <= t))
    return out
