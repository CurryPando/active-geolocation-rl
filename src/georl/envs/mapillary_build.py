"""Batch construction of E1/E2 pano graphs from Mapillary (PLAN.md §6, §8 Phase 2).

Pipeline (scripts/phase2/, each stage resumable):

1. `sample_seeds`  pick diverse seed locations from OSV-5M *test* metadata, far from
                   every OSV-5M *train* image (the cell head was trained on train).
2. `build_location` per seed: search a wide box for 360 panos and recentre on the
                   densest spot (360 coverage is far sparser than OSV-5M's), fetch
                   panos there, thin them, build the graph and trim it to a
                   connected BFS ball of <= max_nodes nodes.
3. render / embed  (scripts) per-node full-FOV views and StreetCLIP embeddings.

This module holds the pure, testable logic. Network and disk I/O live in the scripts.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from georl.envs.mapillary_graph import PanoGraph, PanoNode, bbox_around, build_graph, thin_by_spacing
from georl.geo import EARTH_RADIUS_KM, haversine_km

KM_PER_DEG_LAT = np.pi * EARTH_RADIUS_KM / 180.0


# ------------------------------------------------------------ leak index ---
class LatSortedIndex:
    """Nearest-point distance queries against millions of points without scipy / sklearn.

    Points are sorted by latitude. A query only scans the latitude band within
    `max_km`, which is small for the 1-10 km radii used here.
    """

    def __init__(self, lat: Sequence[float], lon: Sequence[float]):
        lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
        ok = np.isfinite(lat) & np.isfinite(lon)
        order = np.argsort(lat[ok], kind="stable")
        self.lat, self.lon = lat[ok][order], lon[ok][order]

    def __len__(self) -> int:
        return len(self.lat)

    def min_dist_km(self, lat: float, lon: float, max_km: float) -> float:
        """Distance to the nearest indexed point, or inf if none is within max_km."""
        dlat = max_km / KM_PER_DEG_LAT
        lo, hi = np.searchsorted(self.lat, [lat - dlat, lat + dlat])
        if hi <= lo:
            return float("inf")
        d = haversine_km(lat, lon, self.lat[lo:hi], self.lon[lo:hi])
        m = float(np.min(d))
        return m if m <= max_km else float("inf")


# ----------------------------------------------------------------- seeds ---
@dataclass(frozen=True)
class Seed:
    loc_id: str
    lat: float
    lon: float
    country: str
    source_id: str  # the OSV-5M test image the seed came from
    min_train_km: float  # distance to the nearest OSV-5M train image (inf = beyond the search radius)


def sample_seeds(
    lat: np.ndarray,
    lon: np.ndarray,
    country: Sequence[str],
    source_ids: Sequence[str],
    n: int,
    per_country: int,
    min_sep_km: float,
    train_index: LatSortedIndex | None = None,
    min_train_km: float = 0.0,
    rng_seed: int = 0,
    interleave: bool = True,
    existing: np.ndarray | None = None,
    first_id: int = 0,
) -> list[Seed]:
    """Greedy diverse sample: random order, a per-country cap, a minimum seed separation,
    and (optionally) a minimum distance to any training image.

    Rows should already be one per sequence, or a single dense sequence dominates the draw.

    With `interleave`, seeds are reordered round-robin across countries (loc_ids follow
    the new order). Only ~10% of seeds have 360 coverage, so the build walks the list
    until enough succeed. Interleaving means every country gets tried early, instead
    of the US (12k of 81k test sequences) dominating the first attempts.

    To add to an earlier draw, pass its (lat, lon) rows as `existing` (new seeds keep `min_sep_km`
    from them too) and a `first_id` above its ids.
    """
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    country = np.asarray(country, dtype=object)
    order = np.random.default_rng(rng_seed).permutation(len(lat))
    picked: list[Seed] = []
    old = np.empty((0, 2)) if existing is None else np.asarray(existing, float).reshape(-1, 2)
    plat, plon = old[:, 0], old[:, 1]
    counts: dict[str, int] = {}
    probe_km = max(min_train_km * 4, 5.0)
    for i in order:
        if len(picked) >= n:
            break
        c = str(country[i]) if country[i] is not None and country[i] == country[i] else "??"
        if counts.get(c, 0) >= per_country:
            continue
        if len(plat) and np.min(haversine_km(lat[i], lon[i], plat, plon)) < min_sep_km:
            continue
        d_train = train_index.min_dist_km(lat[i], lon[i], probe_km) if train_index is not None else float("inf")
        if d_train < min_train_km:
            continue
        picked.append(Seed(f"{first_id + len(picked):04d}", float(lat[i]), float(lon[i]), c, str(source_ids[i]), d_train))
        plat, plon = np.append(plat, lat[i]), np.append(plon, lon[i])
        counts[c] = counts.get(c, 0) + 1
    if interleave:
        picked = interleave_by_country(picked, first_id)
    return picked


def interleave_by_country(seeds: Sequence[Seed], first_id: int = 0) -> list[Seed]:
    """Round-robin across countries (in order of first appearance), keeping each country's order; renumber loc_ids."""
    groups: dict[str, list[Seed]] = {}
    for sd in seeds:
        groups.setdefault(sd.country, []).append(sd)
    out: list[Seed] = []
    queues = list(groups.values())
    for r in range(max((len(q) for q in queues), default=0)):
        out.extend(q[r] for q in queues if r < len(q))
    return [replace(sd, loc_id=f"{k:04d}") for k, sd in enumerate(out, first_id)]


# ---------------------------------------------------------------- graphs ---
@dataclass(frozen=True)
class BuildConfig:
    """Defaults give ~1.2 km of road per graph (v2, 2026-12-16).

    v1 (10 m spacing, 30 nodes) reached only ~300 m of road, and 187 of 284 graphs had
    no junction. Each Move is one step, so 10 m nodes also waste the step budget.

    Rule: link_radius_m must exceed min_spacing_m. Global thinning drops a crossing
    road's nodes within min_spacing_m of a kept node, so its first surviving node sits
    at least that far from the junction and is only connected through a cross link.
    """

    search_radius_m: float = 3000.0  # locate step: find panos this far from the seed (0 = build at the seed)
    density_radius_m: float = 300.0  # recentre on the spot with the most distinct drives / panos within this radius
    radius_m: float = 300.0
    max_radius_m: float = 1600.0  # the radius doubles until the graph is big enough or this is hit
    min_spacing_m: float = 20.0
    seq_max_gap_m: float = 50.0
    link_radius_m: float = 30.0
    min_nodes: int = 25
    max_nodes: int = 60

    def __post_init__(self) -> None:
        if self.min_spacing_m > 0 and self.link_radius_m <= self.min_spacing_m:
            raise ValueError("link_radius_m must exceed min_spacing_m, or crossing roads never connect")
        if self.seq_max_gap_m <= self.min_spacing_m:
            raise ValueError("seq_max_gap_m must exceed min_spacing_m, or sequences fall apart after thinning")


def build_location(
    seed_lat: float,
    seed_lon: float,
    fetch: Callable[[tuple[float, float, float, float]], list[PanoNode]],
    cfg: BuildConfig = BuildConfig(),
    search: Callable[[tuple[float, float, float, float]], list[PanoNode]] | None = None,
) -> tuple[PanoGraph | None, dict[str, Any]]:
    """Build one location's graph. `fetch(bbox)` returns all panos in a bbox; `search(bbox)`
    (default: fetch) may return a truncated sample, it is only used to locate coverage.
    Both are injected so tests need no network.

    Returns (graph or None, stats). The graph is the BFS ball of <= max_nodes nodes,
    grown from the node nearest the (recentred) centre inside that node's component,
    falling back to the largest component when that one is too small.
    """
    stats: dict[str, Any] = {}
    lat, lon = seed_lat, seed_lon
    if cfg.search_radius_m > 0:
        found = (search or fetch)(bbox_around(seed_lat, seed_lon, cfg.search_radius_m))
        stats["n_search"] = len(found)
        if not found:
            return None, {**stats, "status": "no_panos", "n_panos": 0, "n_nodes": 0, "radius_m": 0.0}
        lat, lon = densest_point(thin_by_spacing(found, cfg.min_spacing_m), cfg.density_radius_m, seed_lat, seed_lon)
        stats["recenter_km"] = round(float(haversine_km(seed_lat, seed_lon, lat, lon)), 3)
    stats["center"] = [round(lat, 6), round(lon, 6)]
    radius = cfg.radius_m
    while True:
        panos = fetch(bbox_around(lat, lon, radius))
        thinned = thin_by_spacing(panos, cfg.min_spacing_m)
        g = build_graph(thinned, cfg.seq_max_gap_m, cfg.link_radius_m)
        ball = _pick_ball(g, lat, lon, cfg.max_nodes)
        stats.update(radius_m=radius, n_panos=len(panos), n_thinned=len(thinned), n_components=len(g.components()) if len(g) else 0)
        if ball is not None and len(ball) >= cfg.min_nodes:
            break
        if radius >= cfg.max_radius_m:
            stats["status"] = "no_panos" if not panos else "too_small"
            stats["n_nodes"] = 0 if ball is None else len(ball)
            return None, stats
        radius = min(radius * 2, cfg.max_radius_m)
    stats.update(graph_stats(ball, seed_lat, seed_lon))
    stats["status"] = "ok"
    return ball, stats


def densest_point(nodes: Sequence[PanoNode], radius_m: float, seed_lat: float, seed_lon: float) -> tuple[float, float]:
    """Recentring target: the node whose radius_m neighbourhood holds the most distinct
    sequences, then the most nodes, then lies nearest the seed.

    Pass *thinned* nodes. Thinning has already removed repeat drives of the same road,
    so several sequences surviving near a spot means several roads meet there. This
    favours junctions over a single straight road (smoke-test loc 0010: one drive,
    30 nodes in a line, so movement could only go forward or back).
    """
    pts = np.array([(n.lat, n.lon) for n in nodes])
    near = haversine_km(pts[:, None, 0], pts[:, None, 1], pts[None, :, 0], pts[None, :, 1]) * 1000.0 <= radius_m
    _, seq_idx = np.unique(np.array([str(n.sequence) for n in nodes]), return_inverse=True)
    onehot = np.zeros((len(nodes), seq_idx.max() + 1), dtype=bool)
    onehot[np.arange(len(nodes)), seq_idx] = True
    n_seqs = (near.astype(np.int32) @ onehot.astype(np.int32) > 0).sum(axis=1)
    counts = near.sum(axis=1)
    to_seed = haversine_km(seed_lat, seed_lon, pts[:, 0], pts[:, 1])
    best = np.lexsort((to_seed, -counts, -n_seqs))[0]
    return float(pts[best, 0]), float(pts[best, 1])


def _pick_ball(g: PanoGraph, lat: float, lon: float, max_nodes: int) -> PanoGraph | None:
    if not len(g):
        return None
    start = g.nearest_node(lat, lon)
    comp = next(c for c in g.components() if start in c)
    sub = g.subgraph(comp)
    if len(sub) < max_nodes:
        largest = g.largest_component()
        if len(largest) > len(sub):
            sub, start = largest, largest.nearest_node(lat, lon)
    return sub.bfs_ball(start, max_nodes)


def graph_stats(g: PanoGraph, seed_lat: float, seed_lon: float) -> dict[str, Any]:
    lens = g.edge_lengths_m()
    nodes = list(g.nodes.values())
    pts = np.array([(n.lat, n.lon) for n in nodes])
    centroid = pts.mean(axis=0)
    times = [n.captured_at for n in nodes if n.captured_at]
    degree = np.array([len(g.edges.get(n.id, {})) for n in nodes])
    return {
        "n_nodes": len(g),
        "n_edges": g.n_edges,
        "edge_m_median": round(float(np.median(lens)), 1) if len(lens) else None,
        "extent_m": round(float(np.max(haversine_km(centroid[0], centroid[1], pts[:, 0], pts[:, 1]))) * 1000, 1),
        "seed_offset_m": round(float(haversine_km(seed_lat, seed_lon, centroid[0], centroid[1])) * 1000, 1),
        "n_junctions": int((degree >= 3).sum()),
        "n_sequences": len({n.sequence for n in nodes}),
        "n_creators": len({n.creator for n in nodes}),
        "creators": sorted({n.creator for n in nodes if n.creator}),
        "captured_min": min(times) if times else None,
        "captured_max": max(times) if times else None,
        "centroid": [round(float(centroid[0]), 6), round(float(centroid[1]), 6)],
    }


__all__ = ["BuildConfig", "LatSortedIndex", "Seed", "build_location", "densest_point", "graph_stats", "interleave_by_country", "sample_seeds"]


def prune_to_rendered(g: PanoGraph, missing: Iterable[str], min_nodes: int) -> PanoGraph | None:
    """Drop nodes whose pano could not be rendered and keep the largest connected rest.

    Returns None when fewer than `min_nodes` connected nodes survive, so the location
    should be dropped rather than served as a fragment.
    """
    missing = set(missing)
    if not missing:
        return g
    rest = g.subgraph(k for k in g.nodes if k not in missing)
    if len(rest) == 0:
        return None
    rest = rest.largest_component()
    return rest if len(rest) >= min_nodes else None
