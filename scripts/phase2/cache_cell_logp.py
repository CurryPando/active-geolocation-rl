"""Phase 2 step 4: run the Phase 1 cell head over every cached Mapillary view.

Writes data/mapillary/cell_logp/:
- ids.npy            view ids ("<node>_h<heading>_z<zoom>"), one per row
- s<seed>.npy        float16 (N, C) per-view cell log-probs, log_softmax(temp_scale * logits)
- s<seed>.json       head path, temp_scale, n_cells, n_views

The envs memory-map these, so swapping heads means re-running this script, not
re-embedding. Rows follow ok_locations() order; ids.npy is rewritten each run and
must match across seeds (checked).

    uv run --extra embed python scripts/phase2/cache_cell_logp.py --seeds 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

import numpy as np  # noqa: E402

from common import DATA, EMB, EMB_SPLIT, ok_locations  # noqa: E402

LOGP = DATA / "cell_logp"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="Phase 1 head seeds to cache")
    args = ap.parse_args()

    import importlib.util

    from georl.perception.cell_head import iter_logits
    from georl.perception.embed import is_done, shard_paths
    from georl.perception.geocells import GeoCells

    # phase1/common.py and phase2/common.py share a module name; load phase1's by path.

    spec = importlib.util.spec_from_file_location("phase1_common", ROOT / "scripts" / "phase1" / "common.py")
    p1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p1)

    cells = GeoCells.load(p1.RUN / "cells.json")
    locs = ok_locations()
    embs, ids = [], []
    for loc in locs:
        if not is_done(EMB, EMB_SPLIT, int(loc)):
            sys.exit(f"location {loc} has no finished embedding shard; run embed_views.py first")
        e, i = shard_paths(EMB, EMB_SPLIT, int(loc))
        embs.append(np.load(e))
        ids.append(np.load(i, allow_pickle=True).astype(str))
    emb = np.concatenate(embs)
    view_ids = np.concatenate(ids)
    if len(set(view_ids)) != len(view_ids):
        sys.exit("duplicate view ids across locations")
    print(f"{len(locs)} locations, {len(emb):,} views, {len(cells)} cells")

    LOGP.mkdir(parents=True, exist_ok=True)
    ids_path = LOGP / "ids.npy"
    if ids_path.exists():
        old = np.load(ids_path, allow_pickle=True).astype(str)
        stale = [s for s in LOGP.glob("s*.npy") if int(s.stem[1:]) not in args.seeds]
        if not np.array_equal(old, view_ids) and stale:
            print(f"view set changed; removing stale caches {[s.name for s in stale]}")
            for s in stale:
                s.unlink()
                s.with_suffix(".json").unlink(missing_ok=True)
    np.save(ids_path, view_ids)

    for seed in args.seeds:
        t0 = time.time()
        model, ck = p1.load_head(seed, len(cells))
        w = float(ck["temp_scale"])
        out = np.lib.format.open_memmap(LOGP / f"s{seed}.npy.tmp", mode="w+", dtype=np.float16, shape=(len(emb), len(cells)))
        start = 0
        for logits in iter_logits(model, emb, device=p1.DEVICE):
            z = w * logits
            z = z - z.max(1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(1, keepdims=True))
            out[start : start + len(lp)] = np.maximum(lp, -60000.0)  # stay inside float16 range
            start += len(lp)
        out.flush()
        del out
        Path(LOGP / f"s{seed}.npy.tmp").replace(LOGP / f"s{seed}.npy")
        meta = {"head": str(p1.head_path(seed)), "temp_scale": w, "n_cells": len(cells), "n_views": len(emb),
                "cells": str(p1.RUN / "cells.json")}
        (LOGP / f"s{seed}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"seed {seed}: wrote {LOGP / f's{seed}.npy'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
