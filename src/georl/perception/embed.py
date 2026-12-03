"""Cache CLIP-family image embeddings for zipped image shards.

Used for OSV-5M on Kaggle (Phase 1) and, later, Mapillary graph views on the laptop
(Phase 2). Each shard writes two files into `out_dir`:

    emb_<split>_<NN>.npy   float16 [N, D]   L2-normalised projected image embeddings
    ids_<split>_<NN>.npy   str     [N]      image ids (zip member stem = OSV-5M csv `id`)

The ids file is written first, then the embeddings, each via an atomic rename. So a
shard counts as done (`is_done`) only once both exist with matching lengths. An
interrupted shard is simply redone.

This file is SELF-CONTAINED ON PURPOSE: it uses only numpy, Pillow, and lazily
imported torch / transformers / huggingface_hub / pandas, and no other georl
modules. scripts/build_kaggle_notebook.py inlines it into the Kaggle notebook
verbatim.
"""

from __future__ import annotations

import io
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

OSV5M_REPO = "osv5m/osv5m"
OSV5M_SHARDS = {"train": 98, "test": 5}  # images/train/00..97.zip, images/test/00..04.zip
# Taken from the header comment in the dataset's loading script. Missing ones are skipped with a warning.
META_COLUMNS = (
    "id",
    "latitude",
    "longitude",
    "country",
    "region",
    "sub-region",
    "city",
    "sequence",
    "captured_at",
    "drive_side",
    "land_cover",
    "climate",
    "creator_username",
)
# Free-text columns are read as strings. Otherwise pandas guesses per chunk and mixes
# types, e.g. a city column that holds both names and numbers.
TEXT_COLUMNS = ("id", "sequence", "creator_username", "country", "region", "sub-region", "city")
FLOAT_COLUMNS = ("latitude", "longitude")
_BAD_IMAGE_ERRORS =(OSError, ValueError, zipfile.BadZipFile, Image.DecompressionBombError)


# ------------------------------------------------------------------ shard files
def shard_paths(out_dir: str | Path, split: str, shard: int) -> tuple[Path, Path]:
    stem = f"{split}_{shard:02d}"
    d = Path(out_dir)
    return d / f"emb_{stem}.npy", d / f"ids_{stem}.npy"


def is_done(out_dir: str | Path, split: str, shard: int) -> bool:
    emb_path, ids_path = shard_paths(out_dir, split, shard)
    if not (emb_path.exists() and ids_path.exists()):
        return False
    try:
        return np.load(emb_path, mmap_mode="r").shape[0] == np.load(ids_path, mmap_mode="r").shape[0]
    except (ValueError, OSError):
        return False


def save_shard(out_dir: str | Path, split: str, shard: int, emb: np.ndarray, ids: np.ndarray) -> None:
    if len(emb) != len(ids):
        raise ValueError("emb and ids length mismatch")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    emb_path, ids_path = shard_paths(out_dir, split, shard)
    for path, arr in ((ids_path, ids), (emb_path, emb)):
        tmp = path.with_name(path.stem + ".tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, path)


def load_embeddings(out_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Concatenate every finished shard of a split: (emb [N, D] float16, ids [N] str, shard numbers)."""
    shards = sorted(
        int(p.stem.rsplit("_", 1)[1]) for p in Path(out_dir).glob(f"emb_{split}_*.npy") if ".tmp" not in p.name
    )
    shards = [s for s in shards if is_done(out_dir, split, s)]
    if not shards:
        return np.zeros((0, 0), np.float16), np.array([], dtype=str), []
    embs, ids = zip(*((np.load(e), np.load(i)) for e, i in (shard_paths(out_dir, split, s) for s in shards)))
    return np.concatenate(embs), np.concatenate(ids), shards


# ----------------------------------------------------------------- zip reading
def list_zip_images(zip_path: str | Path) -> list[tuple[str, str]]:
    """Sorted (member_name, image_id) pairs for every image in the zip. id = file name stem."""
    out = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            base = info.filename.rsplit("/", 1)[-1]
            stem, ext = os.path.splitext(base)
            if ext.lower() in IMAGE_EXTS and not base.startswith("."):
                out.append((info.filename, stem))
    return sorted(out)


def clip_preprocess(img: Image.Image, size: int) -> np.ndarray:
    """CLIP preprocessing: shortest side -> size (bicubic), centre crop, scale to [0, 1], normalise. Returns CHW float32."""
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((nw, nh), Image.Resampling.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    img = img.crop((left, top, left + size, top + size))
    a = (np.asarray(img, dtype=np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
    return np.ascontiguousarray(a.transpose(2, 0, 1))


class ZipImageDataset:
    """Map-style dataset over images inside one zip (works with torch DataLoader, no torch import needed).

    Each worker opens its own ZipFile handle. Unreadable images come back as zeros with
    ok=False, which keeps batch shapes static; they are dropped after embedding.
    """

    def __init__(self, zip_path: str | Path, members: Sequence[str], image_size: int):
        self.zip_path = str(zip_path)
        self.members = list(members)
        self.image_size = image_size
        self._zf: zipfile.ZipFile | None = None

    def __len__(self) -> int:
        return len(self.members)

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_zf"] = None
        return state

    def __getitem__(self, i: int) -> tuple[np.ndarray, int, bool]:
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path)
        try:
            with Image.open(io.BytesIO(self._zf.read(self.members[i]))) as img:
                return clip_preprocess(img, self.image_size), i, True
        except _BAD_IMAGE_ERRORS:
            return np.zeros((3, self.image_size, self.image_size), np.float32), i, False


# ---------------------------------------------------------------------- model
def load_clip(name: str = "geolocal/StreetCLIP", device: str = "cuda", dtype: Any = None):
    """Load a Hugging Face CLIPModel in eval mode (fp16 on GPU, fp32 on CPU by default)."""
    import torch
    from transformers import CLIPModel

    model = CLIPModel.from_pretrained(name)
    if dtype is None:
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    return model.to(device=device, dtype=dtype).eval()


def build_image_encoder(clip_model):
    """Image tower + projection as a plain nn.Module (wrap it in DataParallel for multi-GPU).

    Calls vision_model + visual_projection directly. That is stable across transformers
    versions, unlike the return type of get_image_features.
    """
    import torch

    class ImageEncoder(torch.nn.Module):
        def __init__(self, clip):
            super().__init__()
            self.vision_model = clip.vision_model
            self.visual_projection = clip.visual_projection

        def forward(self, pixel_values):
            return self.visual_projection(self.vision_model(pixel_values=pixel_values).pooler_output)

    return ImageEncoder(clip_model).eval()


def embed_loader(encoder, loader, device: str, dtype, normalize: bool = True):
    """Run the encoder over a DataLoader of (pixels, index, ok). Returns (emb float16, index, ok)."""
    import torch

    feats, idxs, oks = [], [], []
    with torch.inference_mode():
        for x, idx, ok in loader:
            f = encoder(x.to(device=device, dtype=dtype, non_blocking=True)).float()
            if normalize:
                f = torch.nn.functional.normalize(f, dim=-1)
            feats.append(f.cpu().numpy().astype(np.float16))
            idxs.append(idx.numpy())
            oks.append(ok.numpy().astype(bool))
    if not feats:
        return np.zeros((0, 0), np.float16), np.zeros(0, np.int64), np.zeros(0, bool)
    return np.concatenate(feats), np.concatenate(idxs), np.concatenate(oks)


def embed_zip_shard(
    zip_path: str | Path,
    out_dir: str | Path,
    split: str,
    shard: int,
    encoder,
    image_size: int,
    device: str,
    dtype,
    batch_size: int = 256,
    num_workers: int = 4,
    limit: int | None = None,
) -> dict:
    """Embed every image in one zip and save the shard. `limit` embeds only the first N images (smoke test)."""
    import torch

    t0 = time.time()
    members = list_zip_images(zip_path)[:limit]
    ds = ZipImageDataset(zip_path, [m for m, _ in members], image_size)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers, pin_memory=str(device).startswith("cuda")
    )
    emb, idx, ok = embed_loader(encoder, loader, device, dtype)
    ids = np.array([members[i][1] for i in idx], dtype=str)
    failed = ids[~ok].tolist()
    save_shard(out_dir, split, shard, emb[ok], ids[ok])
    dt = time.time() - t0
    return {
        "split": split,
        "shard": shard,
        "n": int(ok.sum()),
        "failed": failed,
        "seconds": round(dt, 1),
        "img_per_s": round(len(members) / dt, 1) if dt > 0 else None,
    }


# ------------------------------------------------------------- OSV-5M download
def download_osv5m_shard(split: str, shard: int, local_dir: str | Path, token: str | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=OSV5M_REPO,
            repo_type="dataset",
            subfolder=f"images/{split}",
            filename=f"{shard:02d}.zip",
            local_dir=str(local_dir),
            token=token,
        )
    )


def download_osv5m_metadata(split: str, local_dir: str | Path, token: str | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=OSV5M_REPO, repo_type="dataset", filename=f"{split}.csv", local_dir=str(local_dir), token=token
        )
    )


def slim_metadata(csv_path: str | Path, out_path: str | Path, columns: Sequence[str] = META_COLUMNS) -> list[str]:
    """Keep only the useful columns, with ids as strings, and save as parquet. Returns the requested columns that were missing."""
    import pandas as pd

    header = list(pd.read_csv(csv_path, nrows=0).columns)
    keep = [c for c in columns if c in header]
    missing = [c for c in columns if c not in header]
    if "id" not in keep:
        raise ValueError(f"{csv_path} has no 'id' column; header: {header[:20]}")
    dtypes = {c: str for c in TEXT_COLUMNS if c in keep} | {c: float for c in FLOAT_COLUMNS if c in keep}
    df = pd.read_csv(csv_path, usecols=keep, dtype=dtypes, low_memory=False)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return missing


# --------------------------------------------------------------- sanity checks
def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def knn_indices(query: np.ndarray, ref: np.ndarray, k: int = 1, device: str = "cpu", chunk: int = 1024) -> np.ndarray:
    """Top-k reference indices by dot product (cosine, for normalised embeddings). Chunked to bound memory."""
    import torch

    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    r = torch.from_numpy(np.ascontiguousarray(ref)).to(device=device, dtype=dtype)
    out = []
    for s in range(0, len(query), chunk):
        q = torch.from_numpy(np.ascontiguousarray(query[s : s + chunk])).to(device=device, dtype=dtype)
        out.append((q @ r.T).topk(k, dim=1).indices.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, k), np.int64)


def nearest_other_group(
    query: np.ndarray,
    ref: np.ndarray,
    query_groups: Sequence,
    ref_groups: Sequence,
    k: int = 32,
    device: str = "cpu",
    chunk: int = 1024,
) -> np.ndarray:
    """For each query, the nearest reference whose group (e.g. Mapillary sequence) differs, or -1 if none in the top k.

    Used for leave-one-sequence-out kNN when queries and references come from the same
    images. Frames from one sequence are near-duplicates, so matching within a sequence
    would make retrieval look far better than it is.
    """
    nn = knn_indices(query, ref, k=min(k, len(ref)), device=device, chunk=chunk)
    qg, rg = np.asarray(query_groups), np.asarray(ref_groups)
    other = rg[nn] != qg[:, None]
    first = other.argmax(axis=1)
    return np.where(other.any(axis=1), nn[np.arange(len(nn)), first], -1)


def geolocation_report(pred_latlon, true_latlon, pred_country=None, true_country=None) -> dict:
    pred, true = np.asarray(pred_latlon, dtype=float), np.asarray(true_latlon, dtype=float)
    d = haversine_km(pred[:, 0], pred[:, 1], true[:, 0], true[:, 1])
    out = {"n": int(len(d)), "median_km": float(np.median(d))}
    for t in (1, 25, 200, 750, 2500):
        out[f"acc@{t}km"] = float(np.mean(d <= t))
    if pred_country is not None and true_country is not None:
        out["country_acc"] = float(np.mean(np.asarray(pred_country) == np.asarray(true_country)))
    return out
