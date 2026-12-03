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


def cell_score_matrix(cells, map_diagonal_km: float = WORLD_DIAGONAL_KM) -> np.ndarray:
    """S[j, i] = score of guessing cell centre j when the truth is cell centre i. (C, C) float32."""
    c = np.asarray(cells, dtype=float)
    return geoguessr_score(pairwise_haversine_km(c, c), map_diagonal_km).astype(np.float32)


def batch_decode(probs, score_matrix=None, method: str = "expected_score") -> np.ndarray:
    """Decode many beliefs at once over the cell centres as candidates. (B, C) probs -> (B,) cell indices.

    "expected_score" is `expected_score_decode` with every cell centre as a candidate:
    argmax_j sum_i P(i) S[j, i]. "argmax" is the most likely cell.
    """
    p = np.asarray(probs, dtype=np.float32)
    if method == "argmax":
        return p.argmax(axis=1)
    if method == "expected_score":
        if score_matrix is None:
            raise ValueError("expected_score needs score_matrix (see cell_score_matrix)")
        return (p @ np.asarray(score_matrix, dtype=np.float32).T).argmax(axis=1)
    raise ValueError(method)


__all__ = ["argmax_decode", "batch_decode", "cell_score_matrix", "expected_score_decode", "expected_scores"]
