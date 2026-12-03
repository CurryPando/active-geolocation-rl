"""Prototype: build small navigable pano graphs from Mapillary (E1/E2 source for M1, PLAN.md §6).

Mapillary imagery is CC-BY-SA 4.0. We keep the creator username on every node so
attribution can be generated. The API (Graph API v4) needs a free client token in
the MAPILLARY_TOKEN environment variable, sent as an `Authorization: OAuth` header
so it never appears in URLs or logs.

Graph construction:

- nodes are 360-degree panoramas (`is_pano=true`) inside a small bbox;
- edges link consecutive images within a capture sequence (if within
  `seq_max_gap_m`) and images from different sequences within `link_radius_m`
  (intersections, overlapping drives);
- each directed edge stores the compass bearing from the source to the target.

STATUS: written against the documented API fields but not yet run against the
live API. The first real run (Phase 0, about 10 locations) should check the field
names and bbox limits.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from georl.geo import EARTH_RADIUS_KM, initial_bearing_deg, pairwise_haversine_km

API_URL = "https://graph.mapillary.com/images"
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

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"nodes": [asdict(n) for n in self.nodes.values()], "edges": self.edges}
        path.write_text(json.dumps(payload, indent=1), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "PanoGraph":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        nodes = {n["id"]: PanoNode(**n) for n in payload["nodes"]}
        return cls(nodes, {k: dict(v) for k, v in payload["edges"].items()})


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


def fetch_panos(
    bbox: tuple[float, float, float, float],
    token: str | None = None,
    limit: int = 2000,
    session: Any = None,
) -> list[PanoNode]:
    """Query Mapillary for 360-degree panos in a (small) bbox."""
    import requests

    token = token or os.environ.get("MAPILLARY_TOKEN")
    if not token:
        raise RuntimeError("set MAPILLARY_TOKEN (free client token from mapillary.com/dashboard/developers)")
    session = session or requests.Session()
    params = {"fields": FIELDS, "bbox": ",".join(f"{v:.6f}" for v in bbox), "is_pano": "true", "limit": limit}
    r = session.get(API_URL, params=params, headers={"Authorization": f"OAuth {token}"}, timeout=30)
    r.raise_for_status()
    nodes = [parse_image(d) for d in r.json().get("data", [])]
    return [n for n in nodes if n is not None]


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
