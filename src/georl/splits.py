"""The frozen location splits (experiments/splits.json).

Until 2026-12-21 every split was recomputed as a permutation of *all* built locations, so adding one
location would have reshuffled them. The file keeps that permutation's order (some scripts take "the
first N"). Written once by `scripts/phase3/freeze_splits.py`.

    train  108  PPO training          } Phase 2's calibration half, in order
    val     40  selection             }
    eval   148  the evaluation half, USED by Phase 2 and H4 / H5 / H7. Training data from now on.
    test        locations built for the H5 follow-up (absent until frozen)
"""

from __future__ import annotations

import json
from pathlib import Path

SPLITS_FILE = Path(__file__).resolve().parents[2] / "experiments" / "splits.json"


def load_splits(path: Path = SPLITS_FILE) -> dict[str, list[str]]:
    sp = json.loads(path.read_text(encoding="utf-8"))["splits"]
    ids = [l for v in sp.values() for l in v]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: a location is in two splits")
    return sp


def calib_eval(path: Path = SPLITS_FILE) -> tuple[list[str], list[str]]:
    """Phase 2's (calibration, evaluation) halves, each in permutation order."""
    sp = load_splits(path)
    return sp["train"] + sp["val"], sp["eval"]


def original_locations(path: Path = SPLITS_FILE) -> list[str]:
    """The 296 locations of the v2 build, sorted. Phase 2 studies and PPO training use only these."""
    return sorted(sum(calib_eval(path), []))
