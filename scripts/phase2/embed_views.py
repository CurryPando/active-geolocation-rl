"""Stage 4: cache StreetCLIP embeddings for every rendered view (laptop GPU, fp16).

Reuses the Phase 1 shard format (georl.perception.embed): one shard per location,
emb/emb_mly_<loc>.npy + emb/ids_mly_<loc>.npy, ids = view ids. Load everything with
`georl.perception.embed.load_embeddings(EMB, "mly")`. Finished shards are skipped.

Cell-head log-likelihoods are *not* cached here: the head is tiny, so the env computes
them from these embeddings at load time, and swapping heads needs no re-embedding.

Usage (PowerShell):
    uv run --extra embed python scripts/phase2/embed_views.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import EMB, EMB_SPLIT, OSV, ok_locations, views_path  # noqa: E402

from georl.perception.embed import build_image_encoder, embed_zip_shard, is_done, load_clip  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import torch

    cfg = json.loads((OSV / "config.json").read_text())  # same encoder + preprocessing as Phase 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CUDA not available; this will be slow (see pyproject's cu132 torch pin)")
    locs = [l for l in ok_locations() if views_path(l).exists() and not is_done(EMB, EMB_SPLIT, int(l))]
    locs = locs[: args.limit] if args.limit else locs
    print(f"{len(locs)} locations to embed with {cfg['model']} on {device}")
    if not locs:
        return
    clip = load_clip(cfg["model"], device)
    encoder = build_image_encoder(clip)
    dtype = next(encoder.parameters()).dtype
    for k, loc in enumerate(locs, 1):
        r = embed_zip_shard(views_path(loc), EMB, EMB_SPLIT, int(loc), encoder, cfg["image_size"], device, dtype,
                            batch_size=args.batch_size, num_workers=args.workers)
        print(f"[{k}/{len(locs)}] {loc}: {r['n']} views, {r['img_per_s']} img/s, failed {len(r['failed'])}", flush=True)


if __name__ == "__main__":
    main()
