"""GeoGuessr-style score, as used by GeoGuesser Bench (arXiv 2611.02698).

    S(d) = 5000 * exp(-10 d / D)

where D is the haversine diagonal of the smallest lat/lon rectangle containing the
map; D = 14,916.862 km for the world map, i.e. a decay constant of 1491.686 km.
GeoGuessr's own rule is unpublished (it also gives a full 5000 within some small
radius); we follow the benchmark's formula and do not round.
"""

from __future__ import annotations

import numpy as np

from georl.geo import geodesic_km

WORLD_DIAGONAL_KM = 14_916.862
MAX_SCORE = 5000.0


def geoguessr_score(distance_km, map_diagonal_km: float = WORLD_DIAGONAL_KM):
    """Score for a guess `distance_km` away from the truth. Accepts scalars or arrays."""
    d = np.asarray(distance_km, dtype=float)
    if np.any(d < 0):
        raise ValueError("distance must be non-negative")
    s = MAX_SCORE * np.exp(-10.0 * d / map_diagonal_km)
    return float(s) if s.ndim == 0 else s


def score_guess(guess, truth, map_diagonal_km: float = WORLD_DIAGONAL_KM) -> tuple[float, float]:
    """(distance_km, score) for a (lat, lon) guess against the (lat, lon) truth, WGS-84 geodesic."""
    d = geodesic_km(guess, truth)
    return d, geoguessr_score(d, map_diagonal_km)
