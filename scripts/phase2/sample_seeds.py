"""Stage 1: sample diverse seed locations for the Mapillary pano graphs.

Seeds come from OSV-5M *test* image locations, so every seed is a place Mapillary
covers. One candidate per sequence, a per-country cap, a minimum separation between
seeds, and a minimum distance to every OSV-5M *train* image. The last rule keeps the
graphs out of the cell head's training data (OSV-5M images are Mapillary images).

Only ~10% of seeds have a 360 pano within 3 km (Phase 2 smoke tests, 2026-12-14), so
oversample heavily. Seeds are interleaved across countries; build_graphs.py walks them
in order and caps *successful* locations per country (--max-ok-per-country).

--force archives the previous run (seeds, manifest, graphs, views, embeddings) to
data/mapillary/_archive/<timestamp>/, so loc_ids never mix between seed files.

--append adds seeds to the existing file instead and archives nothing: ids continue from --first-id, and
new seeds keep --min-sep-km from the old ones. Use a new --seed.

Usage (PowerShell):
    uv run python scripts/phase2/sample_seeds.py --force
    uv run python scripts/phase2/sample_seeds.py --append --first-id 4000 --seed 1 --n 6000 --per-country 120
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import EMB, GRAPHS, MANIFEST, OSV, SEEDS, VIEWS, archive_outputs, read_jsonl  # noqa: E402

from georl.envs.mapillary_build import LatSortedIndex, sample_seeds  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4000, help="number of seeds to draw")
    ap.add_argument("--per-country", type=int, default=40, help="seed cap per country (the ok cap is in build_graphs)")
    ap.add_argument("--min-sep-km", type=float, default=5.0, help="minimum distance between seeds")
    ap.add_argument("--min-train-km", type=float, default=2.0, help="minimum distance to any OSV-5M train image")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=SEEDS)
    ap.add_argument("--force", action="store_true", help="archive the previous run and resample")
    ap.add_argument("--append", action="store_true", help="add seeds to the existing file (see above)")
    ap.add_argument("--first-id", type=int, default=4000, help="--append only: first new loc_id")
    args = ap.parse_args()

    old = list(read_jsonl(args.out)) if args.append else []
    if args.append:
        if args.force or not old:
            sys.exit("--append needs an existing seed file and excludes --force")
        if max(int(s["loc_id"]) for s in old) >= args.first_id:
            sys.exit(f"--first-id {args.first_id} would reuse an existing loc_id")
        if args.seed in {s["sample_args"]["seed"] for s in old}:
            sys.exit(f"--seed {args.seed} was already used for these seeds; pick a new one")
    elif args.out.exists():
        if not args.force:
            sys.exit(f"{args.out} exists; loc_ids in the manifest refer to it. Use --force to archive that run and resample.")
        if args.out == SEEDS:
            archive_outputs((SEEDS, MANIFEST, GRAPHS, VIEWS, EMB))

    import numpy as np
    import pandas as pd

    test = pd.read_parquet(OSV / "meta_test.parquet", columns=["id", "latitude", "longitude", "country", "sequence"])
    test = test.dropna(subset=["latitude", "longitude"]).drop_duplicates("sequence")
    train = pd.read_parquet(OSV / "meta_train.parquet", columns=["latitude", "longitude"])
    print(f"candidates: {len(test):,} test sequences; train index: {len(train):,} images")
    index = LatSortedIndex(train.latitude.values, train.longitude.values)

    seeds = sample_seeds(
        test.latitude.values,
        test.longitude.values,
        test.country.values,
        test.id.values,
        n=args.n,
        per_country=args.per_country,
        min_sep_km=args.min_sep_km,
        train_index=index,
        min_train_km=args.min_train_km,
        rng_seed=args.seed,
        existing=np.array([(s["lat"], s["lon"]) for s in old]) if old else None,
        first_id=args.first_id if args.append else 0,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a" if args.append else "w", encoding="utf-8") as f:
        for s in seeds:
            row = dict(s.__dict__)
            row["min_train_km"] = None if math.isinf(s.min_train_km) else round(s.min_train_km, 3)
            row["sample_args"] = {k: v for k, v in vars(args).items() if k not in ("out", "force", "append", "first_id")}
            f.write(json.dumps(row) + "\n")

    counts = Counter(s.country for s in seeds)
    print(f"wrote {len(seeds)} seeds from {len(counts)} countries -> {args.out}")
    print("most seeds:", ", ".join(f"{c} {k}" for c, k in counts.most_common(10)))
    if len(seeds) < args.n:
        print(f"note: only {len(seeds)} of {args.n} requested; relax --per-country / --min-sep-km / --min-train-km")


if __name__ == "__main__":
    main()
