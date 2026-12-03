"""Phase 1 step 1: build geocells and train the cell head on cached StreetCLIP embeddings.

    uv run python scripts/phase1/train_cell_head.py [--seeds 0 1 2] [--epochs 15]

Writes runs/phase1/cells.json, head_s<seed>.pt (state, config, history, fitted
single-view temperature) and a summary JSON.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict

import numpy as np
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from common import CELL_MAX, CELL_MIN, DATA, DEVICE, RUN, SEEDS, VAL_FRAC, dump, head_path, labels_for  # noqa: E402

from georl.perception.calibration import fit_log_scale  # noqa: E402
from georl.perception.cell_head import TrainConfig, predict_logits, train_cell_head  # noqa: E402
from georl.perception.geocells import build_geocells  # noqa: E402
from georl.perception.osv5m import load_split, sequence_val_mask  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=None, help="train on the first N rows only (smoke test)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    t0 = time.time()
    emb, meta = load_split(DATA, "train")
    if args.limit:
        emb, meta = emb[: args.limit], meta.iloc[: args.limit].reset_index(drop=True)
    val = sequence_val_mask(meta.sequence.values, VAL_FRAC)
    tr = ~val
    print(f"device: {DEVICE}")
    print(f"loaded {len(emb):,} train rows ({val.sum():,} val by sequence) in {time.time() - t0:.0f}s")

    mt = meta[tr]
    cells = build_geocells(
        mt.latitude.values, mt.longitude.values, mt.country.values, mt.region.values, mt["sub-region"].values,
        CELL_MIN, CELL_MAX,
    )
    RUN.mkdir(parents=True, exist_ok=True)
    cells.save(RUN / "cells.json")
    y_val = labels_for(cells, meta[val])
    print(f"{len(cells)} geocells; val labels assigned")

    latlon_tr = meta.loc[tr, ["latitude", "longitude"]].to_numpy()
    x_tr, x_val = emb[tr], emb[val]
    del emb
    summary = {"n_cells": len(cells), "n_train": int(tr.sum()), "n_val": int(val.sum()), "seeds": {}}
    for seed in args.seeds:
        cfg = TrainConfig(epochs=args.epochs, hidden=args.hidden, seed=seed, device=DEVICE)
        res = train_cell_head(x_tr, latlon_tr, x_val, y_val, cells.centers, cfg)
        w = fit_log_scale(predict_logits(res.model, x_val, device=DEVICE), y_val)
        torch.save({"state": res.model.state_dict(), "cfg": asdict(cfg), "history": res.history, "temp_scale": w}, head_path(seed))
        summary["seeds"][seed] = {"final": res.history[-1], "temp_scale": w}
        print(f"seed {seed}: temp scale w={w:.3f}")
    dump(summary, RUN / "train_summary.json")


if __name__ == "__main__":
    main()
