"""Guess decoders (component D, PLAN.md §4).

- `argmax_decode`: centre of the most likely cell.
- `expected_score_decode`: argmax_x E_{g~P}[S(x, g)] over candidate points.
  It hedges between nearby modes, but sticks with one mode when the modes are far
  apart, because the score decays exponentially.
"""

from __future__ import annotations

import numpy as np

from georl.geo import LatLon, pairwise_haversine_km
from georl.rewards.score import WORLD_DIAGONAL_KM, geoguessr_score


def _check(probs, cells) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=float)
    c = np.asarray(cells, dtype=float)
    if p.ndim != 1 or c.shape != (len(p), 2):
        raise ValueError(f"expected probs (N,) and cells (N, 2); got {p.shape} and {c.shape}")
    return p, c


def argmax_decode(probs, cells) -> LatLon:
    p, c = _check(probs, cells)
    i = int(np.argmax(p))
    return LatLon(float(c[i, 0]), float(c[i, 1]))


def expected_scores(probs, cells, candidates, map_diagonal_km: float = WORLD_DIAGONAL_KM) -> np.ndarray:
    """E_{g~P}[S(x, g)] for each candidate x. Cell g is represented by its centre."""
    p, c = _check(probs, cells)
    d = pairwise_haversine_km(candidates, c)  # (K, N)
    return geoguessr_score(d, map_diagonal_km) @ p


def expected_score_decode(
    probs,
    cells,
    candidates=None,
    top_k: int = 50,
    map_diagonal_km: float = WORLD_DIAGONAL_KM,
) -> LatLon:
    """Candidate point with the highest expected score. Default candidates: the top_k cell centres."""
    p, c = _check(probs, cells)
    if candidates is None:
        k = min(top_k, len(p))
        candidates = c[np.argsort(-p, kind="stable")[:k]]
    candidates = np.asarray(candidates, dtype=float).reshape(-1, 2)
    best = int(np.argmax(expected_scores(p, c, candidates, map_diagonal_km)))
    return LatLon(float(candidates[best, 0]), float(candidates[best, 1]))


__all__ = ["argmax_decode", "expected_score_decode", "expected_scores"]
