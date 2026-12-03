"""Semantic geocells (component A's output space, PLAN.md §4).

PIGEON-style: cells follow administrative boundaries, so a cell means something
("Sicily / Messina") and its border falls where visual cues change (road markings,
signage, vegetation often follow admin lines). Built in three steps:

1. Start at the finest admin level: country | region | sub-region.
2. Merge too-small groups (< ``min_count`` training points) up into their parent
   (region, then country). A country is always kept, however small.
3. Split too-large groups (> ``max_count``) into ``ceil(n / max_count)`` pieces with
   spherical k-means, so big admin areas (a Russian oblast, an Australian state) do
   not become one giant cell.

Each cell's representative point is the member closest to the members' spherical
mean. It is always a real street-level location, so it never sits in the sea.

A point is assigned by resolving its admin key (finest level that is a final cell),
then picking the nearest cell centre among that key's pieces. Points whose country
never appeared in training fall back to the nearest centre overall.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

SEP = "|"


def latlon_to_xyz(lat, lon) -> np.ndarray:
    lat, lon = np.radians(np.asarray(lat, dtype=float)), np.radians(np.asarray(lon, dtype=float))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def xyz_to_latlon(xyz) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=float)
    xyz = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    return np.stack([np.degrees(np.arcsin(np.clip(xyz[..., 2], -1, 1))), np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0]))], -1)


def _clean(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x)
    return "" if s.lower() in ("nan", "none", "<na>") else s.replace(SEP, "/")


def admin_keys(country: Sequence, region: Sequence, subregion: Sequence) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keys at country, region and sub-region level. A missing level repeats its parent's key."""
    k0 = np.array([_clean(c) for c in country], dtype=object)
    k1 = np.array([a + SEP + _clean(r) if _clean(r) else a for a, r in zip(k0, region)], dtype=object)
    k2 = np.array([a + SEP + _clean(s) if _clean(s) else a for a, s in zip(k1, subregion)], dtype=object)
    return k0, k1, k2


def _resolve(levels: tuple[np.ndarray, ...], final: set[str]) -> np.ndarray:
    """For each point, the finest key that is a final cell key ("" if none)."""
    out = np.full(len(levels[0]), "", dtype=object)
    for keys in levels:  # coarse to fine, so finer levels overwrite
        hit = np.fromiter((k in final for k in keys), bool, len(keys))
        out[hit] = keys[hit]
    return out


def spherical_kmeans(xyz: np.ndarray, k: int, seed: int = 0, iters: int = 25) -> np.ndarray:
    """Labels from k-means on unit vectors (cosine similarity). k-means++-lite init: random distinct points."""
    rng = np.random.default_rng(seed)
    k = min(k, len(xyz))
    cent = xyz[rng.choice(len(xyz), size=k, replace=False)]
    labels = np.zeros(len(xyz), dtype=np.int64)
    for it in range(iters):
        new = np.argmax(xyz @ cent.T, axis=1)
        if it and np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            m = labels == j
            if m.any():
                v = xyz[m].sum(0)
                cent[j] = v / np.linalg.norm(v)
    return labels


@dataclass
class GeoCells:
    centers: np.ndarray  # (C, 2) lat, lon of each cell's representative point
    keys: list[str]  # admin key of each cell (several cells share a key after a split)
    counts: np.ndarray  # training points per cell
    _key_cells: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.centers = np.asarray(self.centers, dtype=float)
        self.counts = np.asarray(self.counts, dtype=np.int64)
        if not self._key_cells:
            d: dict[str, list[int]] = {}
            for i, k in enumerate(self.keys):
                d.setdefault(k, []).append(i)
            self._key_cells = {k: np.array(v) for k, v in d.items()}
        self._xyz = latlon_to_xyz(self.centers[:, 0], self.centers[:, 1])

    def __len__(self) -> int:
        return len(self.centers)

    @property
    def countries(self) -> np.ndarray:
        return np.array([k.split(SEP, 1)[0] for k in self.keys], dtype=object)

    def assign(self, lat, lon, country, region, subregion) -> np.ndarray:
        """Cell index for each point (see module docstring)."""
        lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        xyz = latlon_to_xyz(lat, lon)
        key = _resolve(admin_keys(country, region, subregion), set(self._key_cells))
        out = np.empty(len(lat), dtype=np.int64)
        order = np.argsort(key, kind="stable")
        sk = key[order]
        bounds = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:]):
            idx = order[a:b]
            cand = self._key_cells.get(sk[a], np.arange(len(self))) if sk[a] else np.arange(len(self))
            out[idx] = cand[np.argmax(xyz[idx] @ self._xyz[cand].T, axis=1)]
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(
            json.dumps({"centers": self.centers.tolist(), "keys": self.keys, "counts": self.counts.tolist()})
        )

    @classmethod
    def load(cls, path: str | Path) -> "GeoCells":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["centers"]), d["keys"], np.array(d["counts"]))


def build_geocells(
    lat,
    lon,
    country: Sequence,
    region: Sequence,
    subregion: Sequence,
    min_count: int = 100,
    max_count: int = 600,
    seed: int = 0,
) -> GeoCells:
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    levels = admin_keys(country, region, subregion)

    # Merge small groups upward: a fine key survives only if it holds >= min_count points
    # that have not already been claimed by a finer surviving key.
    final: set[str] = set(np.unique(levels[0]))  # countries always survive
    claimed = np.zeros(len(lat), dtype=bool)
    for keys in (levels[2], levels[1]):
        free = ~claimed
        uk, inv, cnt = np.unique(keys[free], return_inverse=True, return_counts=True)
        ok = cnt >= min_count
        final |= set(uk[ok])
        claimed[np.flatnonzero(free)[ok[inv]]] = True
    key = _resolve(levels, final)

    xyz = latlon_to_xyz(lat, lon)
    centers, keys, counts = [], [], []
    uk, inv = np.unique(key, return_inverse=True)
    for j, k in enumerate(uk):
        idx = np.flatnonzero(inv == j)
        n_split = int(np.ceil(len(idx) / max_count))
        lab = spherical_kmeans(xyz[idx], n_split, seed=seed) if n_split > 1 else np.zeros(len(idx), np.int64)
        for p in np.unique(lab):
            members = idx[lab == p]
            m = xyz[members].sum(0)
            rep = members[np.argmax(xyz[members] @ (m / np.linalg.norm(m)))]
            centers.append((lat[rep], lon[rep]))
            keys.append(str(k))
            counts.append(len(members))
    cells = GeoCells(np.array(centers), keys, np.array(counts))
    # Recount with the assignment rule itself (nearest piece), which is what labels use.
    cells.counts = np.bincount(cells.assign(lat, lon, country, region, subregion), minlength=len(cells))
    return cells


__all__ = ["GeoCells", "admin_keys", "build_geocells", "latlon_to_xyz", "spherical_kmeans", "xyz_to_latlon"]
