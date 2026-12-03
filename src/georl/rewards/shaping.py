"""Training-time shaping potential Phi_true (PLAN.md §2).

Phi_true is the expected GeoGuessr score of the current belief against the ground
truth. It is geometry-aware and only rises if the belief moves toward the truth,
so it cannot be gamed by confident wrong beliefs. It needs the truth, so it exists
only during training.

Note: with Phi(terminal) := 0 and GRPO groups that share a start state, potential
shaping cancels exactly under group normalisation. It only matters with per-turn
advantages (a critic, gamma < 1, or branch-and-compare forks).
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from georl.decoders import expected_score_decode
from georl.geo import haversine_km
from georl.rewards.score import WORLD_DIAGONAL_KM, geoguessr_score


def phi_true(
    probs: np.ndarray,
    cells: np.ndarray,
    truth: tuple[float, float],
    mode: Literal["expected", "decoded"] = "expected",
    map_diagonal_km: float = WORLD_DIAGONAL_KM,
) -> float:
    """Phi_true(P) = E_{g~P}[S(g, g*)]  (mode="expected")  or  S(decode_D(P), g*)  (mode="decoded")."""
    cells = np.asarray(cells, dtype=float)
    if mode == "expected":
        d = haversine_km(cells[:, 0], cells[:, 1], truth[0], truth[1])
        return float(np.dot(probs, geoguessr_score(d, map_diagonal_km)))
    if mode == "decoded":
        guess = expected_score_decode(probs, cells, map_diagonal_km=map_diagonal_km)
        return geoguessr_score(float(haversine_km(guess.lat, guess.lon, truth[0], truth[1])), map_diagonal_km)
    raise ValueError(f"unknown mode {mode!r}")


def shaped_reward(reward: float, phi_s: float, phi_next: float, gamma: float = 1.0, terminal: bool = False) -> float:
    """r + gamma * Phi(s') - Phi(s), with Phi(terminal) = 0 (Ng et al., 1999)."""
    return reward + (0.0 if terminal else gamma * phi_next) - phi_s
