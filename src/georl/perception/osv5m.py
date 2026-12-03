"""Load cached OSV-5M embeddings with aligned metadata, and split by sequence.

PLAN.md §8 Phase 1 rule: split train/validation by ``sequence``, never by image.
Frames of one Mapillary sequence are near-duplicates, so an image-level split leaks.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from georl.perception.embed import load_embeddings

META_COLS = ["id", "latitude", "longitude", "country", "region", "sub-region", "sequence"]


def load_split(data_dir: str | Path, split: str, columns: list[str] = META_COLS):
    """(emb float16 [N, D], meta DataFrame aligned row-for-row with emb). Images without metadata are dropped."""
    import pandas as pd

    emb, ids, _ = load_embeddings(data_dir, split)
    meta = pd.read_parquet(Path(data_dir) / f"meta_{split}.parquet", columns=columns)
    meta = meta.drop_duplicates("id").set_index("id")
    keep = np.asarray(pd.Index(ids).isin(meta.index))
    if not keep.all():
        emb, ids = emb[keep], ids[keep]
    meta = meta.loc[ids].reset_index()
    return emb, meta


def sequence_val_mask(sequences, val_frac: float = 0.05, salt: str = "georl-val") -> np.ndarray:
    """True for rows whose sequence hashes into the validation fraction. Deterministic, order-free."""
    seqs = np.asarray(sequences, dtype=object)
    uniq, inv = np.unique(seqs, return_inverse=True)
    h = np.array([int(hashlib.md5(f"{salt}:{s}".encode()).hexdigest()[:8], 16) for s in uniq], dtype=np.uint64)
    return (h % np.uint64(10_000) < np.uint64(round(val_frac * 10_000)))[inv]


__all__ = ["load_split", "sequence_val_mask"]
