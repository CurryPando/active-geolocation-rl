"""E1 (look-only) and E2 (pano graph) environments over the Phase 2 Mapillary data (PLAN.md §6).

Data, all under data/mapillary/ (built by scripts/phase2/):

- graphs/<loc>.json       PanoGraph + meta (build stats, junction count, ...)
- views/<loc>.zip         rendered JPEG views + views.json (headings, zooms, missing nodes)
- cell_logp/ids.npy       view ids, one per row
- cell_logp/s<seed>.npy   float16 (N, C) per-view cell log-probs from a Phase 1 head

Episode rules come from `EpisodeEnv` (budget, final answer turn, scoring). Here:

- The true location is the start node's coordinates. As in GeoGuesser Bench, moving
  away does not move the target.
- Headings are the rendered ones (8 by default, 45° apart). `Rotate(delta)` snaps
  `delta` to a multiple of the heading step; a zero snap still costs the step.
- `Move(nid)` must name a neighbour; afterwards the camera faces the rendered heading
  nearest the direction of travel, as in Street View.
- `Zoom(level)` only accepts rendered zoom levels. Zoomed views carry no
  `cell_loglik` (zoom crops are out of distribution for A and go to A2, PLAN.md §4).
- E1 is the same world with Move unsupported and no neighbours in the observation.
- An illegal Move / Zoom still costs a step and returns `info["error"]`.

Observation features: `cell_loglik` (float32 per-cell log-probs of the current view,
full FOV only) and `view_id`. With `serve_images=True`, `obs.image` holds the view's
JPEG bytes.

Everything that touches the truth or other views (`location`, `view_logp`,
`node_view_ids`) is PRIVILEGED: for oracles, analysis and Phi_true only.
"""

from __future__ import annotations

import json
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from georl.envs.base import Abstain, Commit, EpisodeEnv, Invalid, Move, Observation, Rotate, Zoom
from georl.envs.mapillary_graph import PanoGraph, read_graph_meta
from georl.envs.pano_render import parse_view_id, view_id
from georl.geo import LatLon, destination, haversine_km

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "data" / "mapillary"


@dataclass
class Location:
    loc_id: str
    graph: PanoGraph
    headings: tuple[float, ...]
    zooms: tuple[float, ...]
    country: str = ""
    n_junctions: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def has_junction(self) -> bool:
        return self.n_junctions > 0


class MapillaryWorld:
    """Loads the locations and the per-view cell log-prob cache once; envs share it.

    `locations` restricts to a subset of loc ids (e.g. a train/eval split). Nodes are
    kept only if every (heading, zoom 1) view is in the log-prob cache, and edges to
    dropped nodes are removed. The graph files are already trimmed to rendered nodes
    (render_views.py), so in practice nothing is dropped.
    """

    def __init__(self, root: str | Path = DEFAULT_ROOT, head_seed: int = 0, locations: Sequence[str] | None = None,
                 min_nodes: int = 2):
        self.root = Path(root)
        logp_dir = self.root / "cell_logp"
        ids = np.load(logp_dir / "ids.npy", allow_pickle=True).astype(str)
        self.logp = np.load(logp_dir / f"s{head_seed}.npy", mmap_mode="r")
        if len(self.logp) != len(ids):
            raise ValueError("cell_logp ids and log-prob rows differ; re-run cache_cell_logp.py")
        self.head_meta = json.loads((logp_dir / f"s{head_seed}.json").read_text(encoding="utf-8"))
        self.row = {v: i for i, v in enumerate(ids)}
        self.n_cells = self.logp.shape[1]
        cells_path = Path(self.head_meta["cells"])
        if not cells_path.is_absolute():
            cells_path = self.root / cells_path
        cells_json = json.loads(cells_path.read_text(encoding="utf-8"))
        self.cells = np.asarray(cells_json["centers"], dtype=float)
        self.cell_keys: list[str] | None = cells_json.get("keys")  # "CC|region"; country = prefix
        if len(self.cells) != self.n_cells:
            raise ValueError(f"{cells_path} has {len(self.cells)} cells but the cache has {self.n_cells}")

        wanted = sorted(locations) if locations is not None else _ok_locations(self.root)
        self.locations: dict[str, Location] = {}
        for loc in wanted:
            gpath = self.root / "graphs" / f"{loc}.json"
            with zipfile.ZipFile(self.root / "views" / f"{loc}.zip") as zf:
                idx = json.loads(zf.read("views.json"))
            hs = tuple(float(h) for h in idx["headings"])
            zs = tuple(float(z) for z in idx["zooms"])
            g = PanoGraph.from_json(gpath)
            keep = [n for n in g.nodes if all(view_id(n, h, 1.0) in self.row for h in hs)]
            if len(keep) < len(g):
                g = g.subgraph(keep).largest_component() if keep else g.subgraph([])
            if len(g) < min_nodes:
                continue
            meta = read_graph_meta(gpath)
            stats = meta.get("stats", {})
            self.locations[loc] = Location(loc, g, hs, zs, meta.get("seed", {}).get("country", ""),
                                           int(stats.get("n_junctions", 0)), meta)
        if not self.locations:
            raise ValueError(f"no usable locations under {self.root}")
        self.loc_ids = sorted(self.locations)

    def view_logp(self, vid: str) -> np.ndarray | None:
        """PRIVILEGED: cached cell log-probs of a view, or None (zoomed / not cached)."""
        i = self.row.get(vid)
        return None if i is None else np.asarray(self.logp[i], dtype=np.float32)


class PanoGraphEnv(EpisodeEnv):
    """E2 (`allow_move=True`) or E1 (`allow_move=False`) over a MapillaryWorld."""

    def __init__(self, world: MapillaryWorld, step_budget: int = 40, allow_move: bool = True,
                 serve_images: bool = False, start: str = "random", arrive_offset_deg: float = 0.0):
        super().__init__(step_budget)
        if start not in ("random", "center"):
            raise ValueError("start must be 'random' or 'center'")
        self.world, self.allow_move, self.serve_images, self.start = world, allow_move, serve_images, start
        # ABLATION ONLY (H0a heading study): after a move the camera faces travel + this offset, not travel.
        self.arrive_offset_deg = float(arrive_offset_deg)
        base = (Commit, Abstain, Invalid, Rotate, Zoom)
        self.supported_actions = base + ((Move,) if allow_move else ())
        self.location: Location | None = None
        self._node = ""
        self._h = 0
        self._zoom = 1.0
        self._forced: tuple[str, str | None, float | None] | None = None
        self._zip: zipfile.ZipFile | None = None
        self._zip_loc = ""

    @property
    def cells(self) -> np.ndarray:
        """Cell centres (C, 2), for BeliefGuessProvider."""
        return self.world.cells

    # ------------------------------------------------------------- episodes
    def reset_to(self, loc_id: str, start_node: str | None = None, heading_deg: float | None = None,
                 seed: int | None = None) -> Observation:
        """Start a specific episode (evaluation sweeps). Unset parts are drawn from `seed`."""
        if loc_id not in self.world.locations:
            raise KeyError(loc_id)
        self._forced = (loc_id, start_node, heading_deg)
        try:
            return self.reset(seed)
        finally:
            self._forced = None

    def _reset_world(self, rng: np.random.Generator) -> LatLon:
        loc_id, node, heading = self._forced or (None, None, None)
        if loc_id is None:
            loc_id = self.world.loc_ids[int(rng.integers(len(self.world.loc_ids)))]
        loc = self.world.locations[loc_id]
        if node is None:
            node = self._center(loc.graph) if self.start == "center" else list(loc.graph.nodes)[int(rng.integers(len(loc.graph)))]
        if node not in loc.graph.nodes:
            raise KeyError(f"{node} is not a node of {loc_id}")
        self.location, self._node, self._zoom = loc, node, 1.0
        self._h = int(rng.integers(len(loc.headings))) if heading is None else _nearest_index(loc.headings, heading)
        n = loc.graph.nodes[node]
        return LatLon(n.lat, n.lon)

    # -------------------------------------------------------------- actions
    def _apply(self, action: Any) -> dict[str, Any]:
        loc = self.location
        if isinstance(action, Rotate):
            step = 360.0 / len(loc.headings)
            self._h = (self._h + int(round(action.delta_deg / step))) % len(loc.headings)
            return {}
        if isinstance(action, Zoom):
            if not any(abs(action.level - z) < 1e-6 for z in loc.zooms):
                return {"error": f"zoom {action.level} not rendered (have {list(loc.zooms)})"}
            self._zoom = float(action.level)
            return {}
        if isinstance(action, Move):
            nbrs = loc.graph.edges.get(self._node, {})
            if action.neighbor_id not in nbrs:
                return {"error": f"{action.neighbor_id} is not adjacent to {self._node}"}
            self._h = _nearest_index(loc.headings, nbrs[action.neighbor_id] + self.arrive_offset_deg)
            self._node = action.neighbor_id
            return {}
        return {"error": f"unsupported action {action!r}"}

    # ---------------------------------------------------------- observation
    def _observe(self) -> Observation:
        loc = self.location
        heading = loc.headings[self._h]
        vid = view_id(self._node, heading, self._zoom)
        features: dict[str, Any] = {"view_id": vid}
        if self._zoom == 1.0:
            lp = self.view_logp(vid)
            if lp is not None:
                features["cell_loglik"] = lp
        nbrs = tuple(loc.graph.neighbors(self._node)) if self.allow_move else ()
        return Observation(
            node_id=self._node,
            heading_deg=heading,
            step=0,
            steps_remaining=0,
            must_commit=False,
            neighbors=nbrs,
            zoom=self._zoom,
            image=self._image(loc.loc_id, vid) if self.serve_images else None,
            features=features,
        )

    def _image(self, loc_id: str, vid: str) -> bytes | None:
        if self._zip_loc != loc_id:
            if self._zip is not None:
                self._zip.close()
            self._zip = zipfile.ZipFile(self.world.root / "views" / f"{loc_id}.zip")
            self._zip_loc = loc_id
        try:
            return self._zip.read(f"{vid}.jpg")
        except KeyError:
            return None

    # ------------------------------------------------------------ privileged
    def view_logp(self, vid: str) -> np.ndarray | None:
        """PRIVILEGED for any view but the current one: cached cell log-probs served for `vid`."""
        return self.world.view_logp(vid)

    def node_view_ids(self, node_id: str | None = None, zoom: float = 1.0) -> list[str]:
        """PRIVILEGED: every view id at a node (default: the current node)."""
        node = self._node if node_id is None else node_id
        return [view_id(node, h, zoom) for h in self.location.headings]

    @staticmethod
    def _center(g: PanoGraph) -> str:
        pts = np.array([(n.lat, n.lon) for n in g.nodes.values()])
        c = pts.mean(0)
        return g.nearest_node(float(c[0]), float(c[1]))

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
            self._zip = None


class DonorPanoGraphEnv(PanoGraphEnv):
    """NULL CONTROL: the graph, moves and truth of one location, the views of another.

    Each location's views are replaced by those of a fixed donor location (a random
    derangement of the locations). Node i (in sorted order) shows donor node i mod
    n_donor, same heading. The evidence then has no relation to the truth, so any
    gain a truth-aware oracle finds here comes from picking lucky views, not from
    information. Used to calibrate oracle headroom (H0a).
    """

    def __init__(self, world: MapillaryWorld, step_budget: int = 40, allow_move: bool = True, seed: int = 0, **kw):
        super().__init__(world, step_budget, allow_move, **kw)
        ids = list(world.loc_ids)
        rng = np.random.default_rng(seed)
        while True:
            perm = rng.permutation(len(ids))
            if len(ids) < 2 or not np.any(perm == np.arange(len(ids))):
                break
        self.donor = {ids[i]: ids[j] for i, j in enumerate(perm)}
        self._node_maps: dict[str, dict[str, str]] = {}

    def view_logp(self, vid: str) -> np.ndarray | None:
        node, heading, zoom = parse_view_id(vid)
        loc = self.location.loc_id
        m = self._node_maps.get(loc)
        if m is None:
            mine = sorted(self.location.graph.nodes)
            theirs = sorted(self.world.locations[self.donor[loc]].graph.nodes)
            m = self._node_maps[loc] = {n: theirs[i % len(theirs)] for i, n in enumerate(mine)}
        return self.world.view_logp(view_id(m[node], heading, zoom))


class BandDonorPanoGraphEnv(DonorPanoGraphEnv):
    """NULL CONTROL, cross-check for the surrogate null: donors restricted to a distance band.

    Like `DonorPanoGraphEnv`, but each location's donor is drawn from locations in *another
    country* whose centroid lies `min_km`–`max_km` away, so the donor's evidence lands in a
    score regime closer to the real one. Donors may repeat. Locations with no candidate have
    no donor: `covers(loc)` is False and they must be skipped (a biased subset).
    """

    def __init__(self, world: MapillaryWorld, step_budget: int = 40, allow_move: bool = True, seed: int = 0,
                 min_km: float = 300.0, max_km: float = 1500.0, **kw):
        PanoGraphEnv.__init__(self, world, step_budget, allow_move, **kw)
        ids = list(world.loc_ids)
        cent = np.array([location_centroid(world.locations[i]) for i in ids])
        rng = np.random.default_rng(seed)
        self.donor, self.donor_km = {}, {}
        for i, a in enumerate(ids):
            d = haversine_km(cent[i, 0], cent[i, 1], cent[:, 0], cent[:, 1])
            ok = [j for j in range(len(ids)) if min_km <= d[j] <= max_km
                  and world.locations[ids[j]].country != world.locations[a].country]
            if ok:
                j = ok[int(rng.integers(len(ok)))]
                self.donor[a], self.donor_km[a] = ids[j], float(d[j])
        self._node_maps = {}

    def covers(self, loc_id: str) -> bool:
        return loc_id in self.donor


class SurrogateTruthPanoGraphEnv(PanoGraphEnv):
    """NULL CONTROL in the real score regime: real views, a surrogate truth.

    The views, graph and moves are the location's own, but the target is moved to a point
    `r` km from the start node in a uniformly random direction, with `r` drawn from
    `radii_km` (e.g. real look-around errors on the calibration half). The evidence keeps its
    real structure and its real distance to the target, but it says nothing about *which
    direction* the target lies, so an oracle's gain here is luck in roughly the real regime.
    The draw is seeded by (seed, location, start node, start heading), so E1 / E2 / look-around
    runs of the same start share one surrogate (paired contrasts).
    """

    def __init__(self, world: MapillaryWorld, step_budget: int = 40, allow_move: bool = True,
                 radii_km: Sequence[float] = (500.0,), seed: int = 0, **kw):
        super().__init__(world, step_budget, allow_move, **kw)
        self.radii_km = np.asarray(radii_km, dtype=float)
        if self.radii_km.size == 0 or np.any(self.radii_km < 0):
            raise ValueError("radii_km must be non-empty and non-negative")
        self.seed = int(seed)
        self.surrogate_km: float | None = None

    def _reset_world(self, rng: np.random.Generator) -> LatLon:
        real = super()._reset_world(rng)
        key = f"{self.seed}|{self.location.loc_id}|{self._node}|{self._h}".encode()
        r_rng = np.random.default_rng(zlib.crc32(key))
        self.surrogate_km = float(self.radii_km[int(r_rng.integers(self.radii_km.size))])
        return destination(real, float(r_rng.uniform(0.0, 360.0)), self.surrogate_km)


def road_angle_deg(loc: Location, node: str, heading_deg: float) -> float | None:
    """Angle in [0, 90] between a view heading and the nearest road axis at `node`.

    The road axis is taken from the graph's edge bearings (either direction), not from the
    pano's capture compass. 0 = looking along a road, 90 = perpendicular to every road at the
    node. None for a node with no edges.
    """
    brgs = list(loc.graph.edges.get(node, {}).values())
    if not brgs:
        return None
    d = np.abs((heading_deg - np.asarray(brgs, dtype=float) + 180.0) % 360.0 - 180.0)  # [0, 180]
    return float(np.min(np.minimum(d, 180.0 - d)))


def location_centroid(loc: Location) -> tuple[float, float]:
    pts = np.array([(n.lat, n.lon) for n in loc.graph.nodes.values()])
    c = pts.mean(0)
    return float(c[0]), float(c[1])


def make_e1(world: MapillaryWorld, step_budget: int = 40, **kw) -> PanoGraphEnv:
    """E1: look-only (rotate, zoom) on the start pano."""
    return PanoGraphEnv(world, step_budget, allow_move=False, **kw)


def make_e2(world: MapillaryWorld, step_budget: int = 40, **kw) -> PanoGraphEnv:
    """E2: pano graph (rotate, zoom, move)."""
    return PanoGraphEnv(world, step_budget, allow_move=True, **kw)


def _nearest_index(headings: Sequence[float], bearing: float) -> int:
    d = np.abs((np.asarray(headings) - bearing + 180.0) % 360.0 - 180.0)
    return int(np.argmin(d))


def _ok_locations(root: Path) -> list[str]:
    rows: dict[str, dict] = {}
    with (root / "manifest.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[r["loc_id"]] = r
    return sorted(k for k, r in rows.items() if r.get("status") == "ok")
