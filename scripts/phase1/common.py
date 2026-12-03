"""Shared paths and helpers for the Phase 1 scripts (B1, H1, H2)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "osv5m_streetclip"
RUN = ROOT / "runs" / "phase1"
EXP = ROOT / "experiments"
SEEDS = (0, 1, 2)

# Geocell and head settings shared by every Phase 1 script.
CELL_MIN, CELL_MAX = 100, 600
VAL_FRAC = 0.05


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


DEVICE = _device()


def head_path(seed: int) -> Path:
    return RUN / f"head_s{seed}.pt"


def load_head(seed: int, n_cells: int, in_dim: int = 768):
    import torch

    from georl.perception.cell_head import CellHead

    ck = torch.load(head_path(seed), map_location="cpu")
    m = CellHead(in_dim, n_cells, ck["cfg"]["hidden"], ck["cfg"]["dropout"])
    m.load_state_dict(ck["state"])
    return m.to(DEVICE).eval(), ck


def labels_for(cells, meta) -> np.ndarray:
    return cells.assign(meta.latitude.values, meta.longitude.values, meta.country.values, meta.region.values, meta["sub-region"].values)


def dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
