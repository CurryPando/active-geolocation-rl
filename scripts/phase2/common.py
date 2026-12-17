"""Shared paths and helpers for the Phase 2 environment-building scripts.

Layout under data/mapillary/ (gitignored):

    seeds.jsonl              stage 1: candidate seed locations
    manifest.jsonl           stage 2: one row per build attempt (last row per loc_id wins)
    graphs/<loc_id>.json     stage 2: PanoGraph + build stats under "meta"
    views/<loc_id>.zip       stage 3: rendered full-FOV views + views.json index
    emb/emb_mly_<loc>.npy    stage 4: StreetCLIP embeddings (embed.py shard format,
    emb/ids_mly_<loc>.npy             ids = view ids, see georl.envs.pano_render.view_id)
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
OSV = ROOT / "data" / "osv5m_streetclip"
DATA = ROOT / "data" / "mapillary"
SEEDS = DATA / "seeds.jsonl"
MANIFEST = DATA / "manifest.jsonl"
GRAPHS = DATA / "graphs"
VIEWS = DATA / "views"
EMB = DATA / "emb"
OCR = DATA / "ocr"
EMB_SPLIT = "mly"  # embed.py shard name: emb_mly_<int(loc_id)>.npy


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=_jsonable) + "\n")


def latest_manifest() -> dict[str, dict[str, Any]]:
    """loc_id -> the most recent build row."""
    return {r["loc_id"]: r for r in read_jsonl(MANIFEST)}


def ok_locations() -> list[str]:
    return sorted(k for k, r in latest_manifest().items() if r.get("status") == "ok")


def archive_outputs(paths, tag: str = "") -> Path | None:
    """Move existing `paths` to data/mapillary/_archive/<timestamp><tag>/. Nothing is deleted."""
    dest = DATA / "_archive" / (time.strftime("%Y%m%d-%H%M%S") + tag)
    moved = []
    for path in paths:
        if path.exists():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(dest / path.name))
            moved.append(path.name)
    if not moved:
        return None
    print(f"archived {', '.join(moved)} -> {dest}")
    return dest


def graph_path(loc_id: str) -> Path:
    return GRAPHS / f"{loc_id}.json"


def views_path(loc_id: str) -> Path:
    return VIEWS / f"{loc_id}.zip"


def _jsonable(x: Any) -> Any:
    if isinstance(x, float) and x == float("inf"):
        return None
    if hasattr(x, "item"):
        return x.item()
    raise TypeError(f"not JSON serialisable: {type(x)}")


def split_locations(loc_ids: list[str], split_seed: int = 0) -> tuple[list[str], list[str]]:
    """(calibration, evaluation) halves, each in permutation order. Same rule as
    baseline_study.py: permute MapillaryWorld.loc_ids with `split_seed`, first half = calibration."""
    import numpy as np

    perm = np.random.default_rng(split_seed).permutation(len(loc_ids))
    order = [loc_ids[i] for i in perm]
    half = len(loc_ids) // 2
    return order[:half], order[half:]
