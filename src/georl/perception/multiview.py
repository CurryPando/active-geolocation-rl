"""Multi-view episodes from a static image set, for the H2 fusion study.

An episode is an anchor image plus ``n_views - 1`` other images within
``radius_km`` of it. The truth is the anchor's location. Two kinds:

- ``same_sequence``: the other views come from the anchor's own sequence. This is
  the correlated "same road" case where the product rule is expected to collapse.
- ``cross_sequence``: the other views come from *different* sequences (different
  capture runs nearby). Less correlated; closer to the independence assumption.

Views are ordered: the anchor first, then the rest in random order.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

import numpy as np

from georl.geo import haversine_km


def _grid(lat: np.ndarray, lon: np.ndarray, cell_deg: float) -> dict[tuple[int, int], list[int]]:
    g: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, key in enumerate(zip(np.floor(lat / cell_deg).astype(int), np.floor(lon / cell_deg).astype(int))):
        g[key].append(i)
    return g


def build_episodes(
    lat,
    lon,
    sequence,
    n_views: int,
    radius_km: float,
    mode: Literal["same_sequence", "cross_sequence"] = "same_sequence",
    max_episodes: int | None = None,
    seed: int = 0,
) -> np.ndarray:
    """(E, n_views) int array of row indices; column 0 is the anchor. At most one episode per anchor sequence."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    seq = np.asarray(sequence, dtype=object)
    rng = np.random.default_rng(seed)
    by_seq: dict[object, list[int]] = defaultdict(list)
    for i, s in enumerate(seq):
        by_seq[s].append(i)

    grid = None
    cell_deg = max(radius_km / 111.0, 1e-3)
    if mode == "cross_sequence":
        grid = _grid(lat, lon, cell_deg)
    elif mode != "same_sequence":
        raise ValueError(mode)

    episodes = []
    seq_order = list(by_seq)
    rng.shuffle(seq_order)
    for s in seq_order:
        members = np.array(by_seq[s])
        if mode == "same_sequence" and len(members) < n_views:
            continue
        a = int(rng.choice(members))
        if mode == "same_sequence":
            cand = members[members != a]
        else:
            gi, gj = int(np.floor(lat[a] / cell_deg)), int(np.floor(lon[a] / cell_deg))
            near = [i for di in (-1, 0, 1) for dj in (-1, 0, 1) for i in grid.get((gi + di, gj + dj), ())]
            cand = np.array([i for i in near if seq[i] != s], dtype=np.int64)
            if len(cand):  # one view per other sequence, so no single sequence dominates
                cand = cand[rng.permutation(len(cand))]
                _, first = np.unique(seq[cand].astype(str), return_index=True)
                cand = cand[first]
        if len(cand) < n_views - 1:
            continue
        cand = cand[haversine_km(lat[a], lon[a], lat[cand], lon[cand]) <= radius_km]
        if len(cand) < n_views - 1:
            continue
        episodes.append([a, *rng.choice(cand, size=n_views - 1, replace=False).tolist()])
        if max_episodes and len(episodes) >= max_episodes:
            break
    return np.array(episodes, dtype=np.int64).reshape(-1, n_views)


def spatial_components(episodes: np.ndarray, lat, lon, grid_deg: float = 0.1) -> np.ndarray:
    """Component id per episode: episodes are linked when any of their views share a lat/lon grid cell.

    Use it to split episodes into calibration and evaluation halves (and as bootstrap
    clusters) with no shared images and no shared neighbourhood. Splitting cross-sequence
    episodes by anchor sequence alone leaks: their views come from other sequences
    nearby, so the same images can appear in both halves.
    """
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    parent = list(range(len(episodes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[tuple[int, int], int] = {}
    for e, views in enumerate(episodes):
        for v in views:
            key = (int(np.floor(lat[v] / grid_deg)), int(np.floor(lon[v] / grid_deg)))
            if key in owner:
                a, b = find(owner[key]), find(e)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                owner[key] = e
    return np.array([find(e) for e in range(len(episodes))], dtype=np.int64)


def pooled_log_probs(view_log_probs: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Belief after each prefix of views, batched. (E, T, C) per-view log-probs -> (E, T, C) fused log-probs.

    Same rule as LogPoolBelief: log P_t ∝ (alpha / t**beta) * sum_{i<=t} log p_i.
    """
    from georl.perception.calibration import log_softmax

    csum = np.cumsum(view_log_probs, axis=1)
    t = np.arange(1, view_log_probs.shape[1] + 1, dtype=float)
    return log_softmax((alpha / t**beta)[None, :, None] * csum, axis=-1)


__all__ = ["build_episodes", "pooled_log_probs", "spatial_components"]
