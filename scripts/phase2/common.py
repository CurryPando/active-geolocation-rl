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

import contextlib
import json
import os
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


@contextlib.contextmanager
def file_lock(path: Path, timeout_s: float = 60.0):
    """Exclusive lock via `<path>.lock`, so build_graphs.py and render_views.py can share the manifest."""
    lock, t0 = path.with_name(path.name + ".lock"), time.time()
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except (FileExistsError, PermissionError):  # PermissionError: Windows, while the holder deletes it
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"{lock} held for {timeout_s:.0f} s; delete it if no script is running")
            time.sleep(0.02)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path), path.open("a", encoding="utf-8") as f:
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


def split_locations() -> tuple[list[str], list[str]]:
    """(calibration, evaluation) halves, each in permutation order, from the frozen experiments/splits.json."""
    from georl.splits import calib_eval

    return calib_eval()
