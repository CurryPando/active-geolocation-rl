"""Prototype: build small navigable pano graphs from Mapillary (E1/E2 source for M1, PLAN.md §6).

Mapillary imagery is CC-BY-SA 4.0. We keep the creator username on every node so
attribution can be generated. The API (Graph API v4) needs a free client token in
the MAPILLARY_TOKEN environment variable, or a `MAPILLARY_TOKEN=...` line in a
gitignored `.env` file in the working directory or a parent. It is sent as an
`Authorization: OAuth` header so it never appears in URLs or logs.

Graph construction:

- nodes are 360-degree panoramas (`is_pano=true`) inside a small bbox;
- edges link consecutive images within a capture sequence (if within
  `seq_max_gap_m`) and images from different sequences within `link_radius_m`
  (intersections, overlapping drives);
- each directed edge stores the compass bearing from the source to the target.

STATUS: single-location building was checked against the live API in Phase 0
(10 locations, 2026-12-02). The batch pipeline (scripts/phase2/) adds spacing
thinning, BFS trimming to a target size, retries and bbox tiling on top.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from georl.geo import EARTH_RADIUS_KM, haversine_km, initial_bearing_deg, pairwise_haversine_km

GRAPH_URL = "https://graph.mapillary.com"
API_URL = f"{GRAPH_URL}/images"
MAX_LIMIT = 2000  # the images endpoint never returns more than this per request
FIELDS = "id,computed_geometry,geometry,is_pano,sequence,captured_at,compass_angle,computed_compass_angle,creator"


@dataclass(frozen=True)
class PanoNode:
    id: str
    lat: float
    lon: float
    compass_deg: float | None
    sequence: str | None
    captured_at: int | None  # ms since epoch
    creator: str | None = None


@dataclass
class PanoGraph:
    nodes: dict[str, PanoNode] = field(default_factory=dict)
    edges: dict[str, dict[str, float]] = field(default_factory=dict)  # src -> {dst: bearing_deg}

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        return sum(len(v) for v in self.edges.values()) // 2

    def neighbors(self, node_id: str) -> list[tuple[str, float]]:
        return sorted(self.edges.get(node_id, {}).items())

    def add_edge(self, a: str, b: str) -> None:
        if a == b:
            return
        pa, pb = self.nodes[a], self.nodes[b]
        self.edges.setdefault(a, {})[b] = initial_bearing_deg((pa.lat, pa.lon), (pb.lat, pb.lon))
        self.edges.setdefault(b, {})[a] = initial_bearing_deg((pb.lat, pb.lon), (pa.lat, pa.lon))

    def components(self) -> list[set[str]]:
        seen: set[str] = set()
        comps = []
        for start in self.nodes:
            if start in seen:
                continue
            comp, stack = set(), [start]
            while stack:
                n = stack.pop()
                if n in comp:
                    continue
                comp.add(n)
                stack.extend(self.edges.get(n, {}))
            seen |= comp
            comps.append(comp)
        return sorted(comps, key=len, reverse=True)

    def subgraph(self, keep: Iterable[str]) -> "PanoGraph":
        keep = set(keep)
        g = PanoGraph({k: self.nodes[k] for k in keep})
        for a in keep:
            nbrs = {b: brg for b, brg in self.edges.get(a, {}).items() if b in keep}
            if nbrs:
                g.edges[a] = nbrs
        return g

    def largest_component(self) -> "PanoGraph":
        comps = self.components()
        return self.subgraph(comps[0]) if comps else PanoGraph()

    def nearest_node(self, lat: float, lon: float) -> str:
        if not self.nodes:
            raise ValueError("empty graph")
        ids = list(self.nodes)
        pts = np.array([(self.nodes[i].lat, self.nodes[i].lon) for i in ids])
        return ids[int(np.argmin(pairwise_haversine_km(np.array([[lat, lon]]), pts)[0]))]

    def bfs_ball(self, start: str, max_nodes: int) -> "PanoGraph":
        """Connected subgraph of the first `max_nodes` nodes reached by BFS from `start`.

        Neighbours are expanded nearest-first, so the ball grows evenly along every road
        instead of running down one sequence.
        """
        start_node = self.nodes[start]
        order, seen, queue = [], {start}, deque([start])
        while queue and len(order) < max_nodes:
            n = queue.popleft()
            order.append(n)
            nbrs = [b for b in self.edges.get(n, {}) if b not in seen]
            nbrs.sort(key=lambda b: (self.nodes[b].lat - start_node.lat) ** 2 + (self.nodes[b].lon - start_node.lon) ** 2)
            for b in nbrs:
                seen.add(b)
                queue.append(b)
        return self.subgraph(order)

    def edge_lengths_m(self) -> np.ndarray:
        out = []
        for a, nbrs in self.edges.items():
            for b in nbrs:
                if a < b:
                    pa, pb = self.nodes[a], self.nodes[b]
                    out.append(pairwise_haversine_km(np.array([[pa.lat, pa.lon]]), np.array([[pb.lat, pb.lon]]))[0, 0] * 1000.0)
        return np.array(out)

    def to_json(self, path: str | Path, meta: dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"nodes": [asdict(n) for n in self.nodes.values()], "edges": self.edges}
        if meta is not None:
            payload["meta"] = meta
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def from_json(cls, path: str | Path) -> "PanoGraph":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        nodes = {n["id"]: PanoNode(**n) for n in payload["nodes"]}
        return cls(nodes, {k: dict(v) for k, v in payload["edges"].items()})


def read_graph_meta(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8")).get("meta", {})


def bbox_around(lat: float, lon: float, radius_m: float) -> tuple[float, float, float, float]:
    """(min_lon, min_lat, max_lon, max_lat): the order Mapillary's bbox parameter expects."""
    dlat = np.degrees(radius_m / (EARTH_RADIUS_KM * 1000.0))
    dlon = np.degrees(radius_m / (EARTH_RADIUS_KM * 1000.0 * np.cos(np.radians(lat))))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def parse_image(d: dict[str, Any]) -> PanoNode | None:
    geom = d.get("computed_geometry") or d.get("geometry")
    if not geom or "coordinates" not in geom:
        return None
    lon, lat = geom["coordinates"][:2]
    compass = d.get("computed_compass_angle", d.get("compass_angle"))
    seq = d.get("sequence")
    if isinstance(seq, dict):
        seq = seq.get("id")
    creator = d.get("creator")
    if isinstance(creator, dict):
        creator = creator.get("username")
    return PanoNode(
        id=str(d["id"]),
        lat=float(lat),
        lon=float(lon),
        compass_deg=None if compass is None else float(compass),
        sequence=None if seq is None else str(seq),
        captured_at=None if d.get("captured_at") is None else int(d["captured_at"]),
        creator=creator,
    )


TOKEN_HELP = (
    "no Mapillary token: set $env:MAPILLARY_TOKEN in this shell, or put a line MAPILLARY_TOKEN=MLY|... "
    "in a .env file at the repo root (free client token from mapillary.com/dashboard/developers)"
)


def token_from_env_file(start: str | Path | None = None) -> str | None:
    """MAPILLARY_TOKEN from the nearest .env file in `start` (default: cwd) or its parents."""
    here = Path(start or Path.cwd()).resolve()
    for d in (here, *here.parents):
        f = d / ".env"
        if f.is_file():
            for line in f.read_text(encoding="utf-8-sig").splitlines():
                key, sep, value = line.strip().partition("=")
                if sep and key.strip().removeprefix("export ").strip() == "MAPILLARY_TOKEN":
                    return value.strip().strip("'\"") or None
            return None
    return None


def mapillary_token(token: str | None = None) -> str:
    """Explicit token, else $MAPILLARY_TOKEN, else the nearest .env file. Raises if none is found."""
    token = token or os.environ.get("MAPILLARY_TOKEN") or token_from_env_file()
    if not token:
        raise RuntimeError(TOKEN_HELP)
    return token


_token = mapillary_token


def get_json(session: Any, url: str, params: dict, token: str, retries: int = 4, backoff_s: float = 2.0) -> dict:
    """GET with the token in the Authorization header. Retries 429 / 5xx / network errors with backoff."""
    import requests

    for attempt in range(retries + 1):
        last = attempt == retries
        try:
            r = session.get(url, params=params, headers={"Authorization": f"OAuth {token}"}, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            if last:
                raise
        else:
            status = getattr(r, "status_code", 200)
            if not (status == 429 or status >= 500) or last:
                r.raise_for_status()
                return r.json()
        time.sleep(backoff_s * 2**attempt)
    raise AssertionError("unreachable")


def fetch_panos(
    bbox: tuple[float, float, float, float],
    token: str | None = None,
    limit: int = MAX_LIMIT,
    session: Any = None,
    max_depth: int = 2,
) -> list[PanoNode]:
    """Query Mapillary for 360-degree panos in a (small) bbox.

    If a request comes back full (`limit` results, so probably truncated), the bbox
    is split into quadrants and re-queried, up to `max_depth` times.
    """
    import requests

    token = _token(token)
    session = session or requests.Session()
    params = {"fields": FIELDS, "bbox": ",".join(f"{v:.6f}" for v in bbox), "is_pano": "true", "limit": limit}
    data = get_json(session, API_URL, params, token).get("data", [])
    if len(data) >= limit and max_depth > 0:
        x0, y0, x1, y1 = bbox
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        found: dict[str, PanoNode] = {}
        for q in ((x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)):
            for n in fetch_panos(q, token, limit, session, max_depth - 1):
                found[n.id] = n
        return list(found.values())
    nodes = [parse_image(d) for d in data]
    return [n for n in nodes if n is not None]


def fetch_image_fields(image_id: str, fields: str, token: str | None = None, session: Any = None) -> dict:
    """Fields of one image, e.g. `thumb_2048_url`. Thumbnail URLs are signed and expire, so fetch them just before use."""
    import requests

    return get_json(session or requests.Session(), f"{GRAPH_URL}/{image_id}", {"fields": fields}, _token(token))


def thin_by_spacing(nodes: Iterable[PanoNode], min_spacing_m: float) -> list[PanoNode]:
    """Keep a node only if no already-kept node (of any sequence) is within `min_spacing_m`.

    Sequences are processed longest first, each in capture order. That does two jobs:

    - 360 sequences are often captured every 2-3 m; without thinning a 25-node graph
      covers under 100 m of road.
    - Popular roads are driven many times. Per-sequence thinning kept every drive, so
      a graph became a clump of parallel duplicates (Phase 2 smoke test, loc 0000:
      4 drives, 30 nodes within 39 m, degree up to 10). Later drives now only add
      nodes where the road is not already covered.
    """
    nodes = list(nodes)
    if min_spacing_m <= 0 or not nodes:
        return nodes
    by_seq: dict[str | None, list[PanoNode]] = defaultdict(list)
    for n in nodes:
        by_seq[n.sequence].append(n)
    groups = sorted(by_seq.items(), key=lambda kv: (kv[0] is None, -len(kv[1]), str(kv[0])))
    kept: list[PanoNode] = []
    klat, klon = np.empty(len(nodes)), np.empty(len(nodes))
    for _, seq_nodes in groups:
        seq_nodes.sort(key=lambda n: (n.captured_at is None, n.captured_at or 0, n.id))
        for n in seq_nodes:
            k = len(kept)
            if k and np.min(haversine_km(n.lat, n.lon, klat[:k], klon[:k])) * 1000.0 < min_spacing_m:
                continue
            klat[k], klon[k] = n.lat, n.lon
            kept.append(n)
    return kept


def _dist_m(a: PanoNode, b: PanoNode) -> float:
    return float(pairwise_haversine_km(np.array([[a.lat, a.lon]]), np.array([[b.lat, b.lon]]))[0, 0] * 1000.0)


def build_graph(nodes: Iterable[PanoNode], seq_max_gap_m: float = 30.0, link_radius_m: float = 12.0) -> PanoGraph:
    g = PanoGraph({n.id: n for n in nodes})
    if not g.nodes:
        return g
    ids = list(g.nodes)
    pts = np.array([(g.nodes[i].lat, g.nodes[i].lon) for i in ids])
    dist_m = pairwise_haversine_km(pts, pts) * 1000.0
    index = {nid: k for k, nid in enumerate(ids)}

    by_seq: dict[str, list[PanoNode]] = defaultdict(list)
    for n in g.nodes.values():
        if n.sequence is not None:
            by_seq[n.sequence].append(n)
    for seq_nodes in by_seq.values():
        seq_nodes.sort(key=lambda n: (n.captured_at is None, n.captured_at or 0))
        for a, b in zip(seq_nodes, seq_nodes[1:]):
            if dist_m[index[a.id], index[b.id]] <= seq_max_gap_m:
                g.add_edge(a.id, b.id)

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = g.nodes[ids[i]], g.nodes[ids[j]]
            if a.sequence != b.sequence and dist_m[i, j] <= link_radius_m:
                g.add_edge(a.id, b.id)
    return g
