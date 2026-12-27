"""Generate the Kaggle notebooks from the repo's modules.

    embed_osv5m.ipynb   Phase 1    src/georl/perception/embed.py
    vlm_probe.ipynb     Phase 3b   src/georl/vlm/runner.py

Each notebook inlines its module verbatim (via %%writefile), so the repo stays the single
source of truth. Re-run this script after changing a module; a test fails if a committed
notebook is stale.

    uv run python scripts/build_kaggle_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMBED_SRC = ROOT / "src" / "georl" / "perception" / "embed.py"
OUT = ROOT / "notebooks" / "kaggle" / "embed_osv5m.ipynb"
RUNNER_SRC = ROOT / "src" / "georl" / "vlm" / "runner.py"
VLM_OUT = ROOT / "notebooks" / "kaggle" / "vlm_probe.ipynb"

INTRO = """\
# Cache StreetCLIP embeddings for OSV-5M

Phase 1 of PLAN.md. This notebook embeds OSV-5M images with StreetCLIP and saves
L2-normalised fp16 embeddings (ViT-L/14-336, 768-d) plus ids and slimmed metadata to
`/kaggle/working/osv5m_streetclip/`.

**Before running**

- **Settings:** Accelerator **GPU T4 x2**, Internet **On** (needs a phone-verified account).
- **Optional:** add a Kaggle secret `HF_TOKEN` (Add-ons → Secrets) to avoid anonymous rate limits.
- **First time:** set `SMOKE_TEST = True` and run all cells interactively. Check the images/s figure and the sanity check, then set it back to `False`.

**Running for real**

- Use **Save Version → Save & Run All (Commit)**. It runs in the background (12 h cap), and the output is kept.
- Shards that are already done are skipped. To continue in a later session, add this notebook's previous output as an input (**Add Input → Notebook Output**). The resume cell copies it over.

**Getting the output onto the laptop**

`kaggle kernels output <user>/<notebook-slug> -p data/osv5m_streetclip`

**Licenses:** OSV-5M is CC-BY-SA 4.0. StreetCLIP is CC-BY-NC 4.0 (research only). Keep the output dataset private.
"""

CONFIG = """\
from pathlib import Path

# OSV-5M has images/train/00..97.zip (~2.5 GB, ~50k images each) and images/test/00..04.zip.
# At ~39 img/s (smoke test, 2x T4): test ~1.5 h + 20 train zips x ~23 min ~ 9.5 h, so one session (~1M train images).
SHARDS = {"test": list(range(5)), "train": list(range(0, 20))}
MODEL_NAME = "geolocal/StreetCLIP"
OUT_DIR = Path("/kaggle/working/osv5m_streetclip")  # saved output (~20 GB cap)
ZIP_DIR = Path("/tmp/osv5m_zips")  # scratch, not saved; one zip at a time
META_DIR = Path("/tmp/osv5m_meta")
BATCH_SIZE = 256  # total across both GPUs
NUM_WORKERS = 4
TIME_BUDGET_H = 11.0  # don't start a new shard after this many hours (session cap is ~12 h)
SMOKE_TEST = False  # True: embed the first 2,000 test images only, into OUT_DIR/smoke
SANITY_QUERIES = 20_000  # test images used for the kNN sanity check
"""

ENV_CHECK = """\
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /kaggle/working /tmp
import json, shutil, time
import numpy as np, pandas as pd, torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs:", torch.cuda.device_count())
import georl_embed as ge

HF_TOKEN = None
try:
    from kaggle_secrets import UserSecretsClient
    HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    print("No HF_TOKEN secret found; downloading anonymously.")
"""

RESUME = """\
# Copy finished shards from previous runs attached as inputs (Add Input -> Notebook Output).
OUT_DIR.mkdir(parents=True, exist_ok=True)
for prev in Path("/kaggle/input").rglob("osv5m_streetclip"):
    if prev.is_dir():
        for f in prev.iterdir():
            if f.is_file() and not (OUT_DIR / f.name).exists():
                shutil.copy2(f, OUT_DIR / f.name)
print(sorted(p.name for p in OUT_DIR.glob("*.npy")))
"""

METADATA = """\
for split in SHARDS:
    out = OUT_DIR / f"meta_{split}.parquet"
    if out.exists():
        continue
    csv_path = ge.download_osv5m_metadata(split, META_DIR, HF_TOKEN)
    missing = ge.slim_metadata(csv_path, out)
    print(split, "rows:", len(pd.read_parquet(out, columns=["id"])), "| missing columns:", missing)
    csv_path.unlink()
"""

MODEL = """\
device = "cuda"
clip = ge.load_clip(MODEL_NAME, device)
dtype = next(clip.parameters()).dtype
image_size = clip.config.vision_config.image_size
encoder = ge.build_image_encoder(clip)
if torch.cuda.device_count() > 1:
    encoder = torch.nn.DataParallel(encoder)
(OUT_DIR / "config.json").write_text(json.dumps({
    "model": MODEL_NAME, "image_size": image_size, "dtype": str(dtype), "normalized": True,
    "preprocess": "shortest side -> image_size bicubic, centre crop, CLIP mean/std",
    "embedding_dim": clip.config.projection_dim,
}, indent=1))
print("image_size", image_size, "| projection_dim", clip.config.projection_dim, "| dtype", dtype)
"""

SMOKE = """\
if SMOKE_TEST:
    zp = ge.download_osv5m_shard("test", 0, ZIP_DIR, HF_TOKEN)
    stats = ge.embed_zip_shard(zp, OUT_DIR / "smoke", "test", 0, encoder, image_size, device, dtype,
                               BATCH_SIZE, NUM_WORKERS, limit=2000)
    print({k: v for k, v in stats.items() if k != "failed"}, "| failed:", len(stats["failed"]))
    est_h = 5_000_000 / stats["img_per_s"] / 3600
    print(f"~{stats['img_per_s']} img/s -> full train set would take ~{est_h:.1f} h")
"""

LOOP = """\
t_start = time.time()
log_path = OUT_DIR / "progress.jsonl"
todo = [] if SMOKE_TEST else [(s, k) for s, ks in SHARDS.items() for k in ks]
for split, shard in todo:
    if ge.is_done(OUT_DIR, split, shard):
        print(f"skip {split}/{shard:02d} (done)")
        continue
    elapsed_h = (time.time() - t_start) / 3600
    if elapsed_h > TIME_BUDGET_H:
        print(f"time budget reached after {elapsed_h:.1f} h; rerun with this output as input to continue")
        break
    zp = ge.download_osv5m_shard(split, shard, ZIP_DIR, HF_TOKEN)
    stats = ge.embed_zip_shard(zp, OUT_DIR, split, shard, encoder, image_size, device, dtype, BATCH_SIZE, NUM_WORKERS)
    zp.unlink()
    with log_path.open("a") as fh:
        fh.write(json.dumps(stats) + "\\n")
    print(f"{split}/{shard:02d}: n={stats['n']} failed={len(stats['failed'])} "
          f"{stats['img_per_s']} img/s, {stats['seconds'] / 60:.1f} min | total {(time.time() - t_start) / 3600:.2f} h")
"""

SANITY = """\
# Sanity check: embedding stats + a 1-NN retrieval geolocation baseline.
# - Full run: test queries vs train references.
# - Smoke run (or no train shards yet): leave-one-sequence-out kNN within the test embeddings.
# The nearest neighbour is never from the query's own Mapillary sequence (near-duplicate frames).
# Compare country_acc with majority_country_acc: if they are close, preprocessing or id matching is broken.
del encoder, clip
torch.cuda.empty_cache()
src = OUT_DIR / "smoke" if SMOKE_TEST else OUT_DIR
emb_te, ids_te, sh_te = ge.load_embeddings(src, "test")
emb_tr, ids_tr, sh_tr = ge.load_embeddings(OUT_DIR, "train") if not SMOKE_TEST else (emb_te[:0], ids_te[:0], [])
for name, e in (("test", emb_te), ("train", emb_tr)):
    if len(e):
        n = np.linalg.norm(e.astype(np.float32), axis=1)
        print(f"{name}: {e.shape}, NaNs={int(np.isnan(e).sum())}, norm min/max={n.min():.3f}/{n.max():.3f}")

def load_meta(split, ids):
    m = pd.read_parquet(OUT_DIR / f"meta_{split}.parquet").drop_duplicates("id").set_index("id").reindex(ids)
    print(f"{split}: {int(m['latitude'].isna().sum())} of {len(ids)} ids have no metadata")
    groups = m["sequence"].fillna(pd.Series(ids, index=m.index)) if "sequence" in m else pd.Series(ids, index=m.index)
    return m, groups.to_numpy()

if len(emb_te):
    m_te, g_te = load_meta("test", ids_te)
    if len(emb_tr):
        mode, emb_ref, (m_ref, g_ref) = "test vs train", emb_tr, load_meta("train", ids_tr)
    else:
        mode, emb_ref, m_ref, g_ref = "leave-one-sequence-out within test", emb_te, m_te, g_te
    rng = np.random.default_rng(0)
    q = rng.choice(len(emb_te), size=min(SANITY_QUERIES, len(emb_te)), replace=False)
    nn = ge.nearest_other_group(emb_te[q], emb_ref, g_te[q], g_ref, device=device)
    found = nn >= 0
    report = ge.geolocation_report(
        m_ref[["latitude", "longitude"]].to_numpy()[nn[found]], m_te[["latitude", "longitude"]].to_numpy()[q[found]],
        m_ref["country"].to_numpy()[nn[found]], m_te["country"].to_numpy()[q[found]],
    )
    report["mode"], report["queries_without_neighbour"] = mode, int((~found).sum())
    report["majority_country_acc"] = float(m_ref["country"].value_counts(normalize=True).iloc[0])
    report["train_shards"] = sh_tr
    print(json.dumps(report, indent=1))
    (src / "sanity_knn.json").write_text(json.dumps(report, indent=1))
else:
    print("No test embeddings found.")
"""


# ------------------------------------------------------------------ vlm_probe.ipynb
VLM_INTRO = """\
# Frozen VLM probes: H3 and H6

Phase 3b of PLAN.md. Runs Qwen3.5 on the prompts in the `georl-vlm-probe` bundle and saves its answers. The
bundle has no true locations; scoring happens on the laptop.

**Before running**

- **Input:** the private dataset with `jobs.jsonl` and `images.zip` (from `runs/phase3b/bundle/`).
- **Settings:** Accelerator **GPU T4 x2**, Internet **On**.
- **Optional:** a Kaggle secret `HF_TOKEN`, to avoid anonymous rate limits.

**Two runs**, both with **Save Version → Save & Run All (Commit)**. That runs in the background and keeps the log and
the output; an interactive session can be cancelled part-way.

1. `STAGE = "dev"`. This answers the validation prompts, checks batching and prints the speed. Download the
   output and run `scripts/phase3b/analyse.py --dev`. Prompts may still change after this.
2. `STAGE = "full"`. Prompts are frozen from here on.

If the time budget runs out, add this notebook's previous output as an input (**Add Input → Notebook Output**)
and run again. Finished answers are skipped.

**Licenses:** Mapillary images are CC-BY-SA 4.0. Keep the dataset private.
"""

VLM_CONFIG = """\
STAGE = "dev"  # "dev" first, then "full"
MODELS = [  # run in this order; blocks are start indices (experiments/H3_belief_text/README.md)
    {"name": "Qwen/Qwen3.5-4B", "gpus": 1, "blocks": ["0", "1", "2"]},  # primary: one copy per GPU
    {"name": "Qwen/Qwen3.5-9B", "gpus": 2, "blocks": ["0"], "batch_h6": 12},  # secondary: one copy across both GPUs; 24 ran out of memory
]
TIME_BUDGET_H = 11.0  # for all models together (the session cap is about 12 h)
OUT_DIR = "/kaggle/working/vlm_probe"
"""

VLM_SETUP = """\
!nvidia-smi --query-gpu=name,memory.total --format=csv
# pip may report conflicts with litellm, datasets or gradio. This notebook does not use them.
!pip install -q "transformers==5.25.1" accelerate
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import vlm_runner as vr

try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    print("No HF_TOKEN secret found; downloading anonymously.")
"""

VLM_RESUME = """\
# Find the bundle, and copy answers from previous runs attached as inputs.
BUNDLE = vr.find_bundle("/kaggle/input")
OUT = Path(OUT_DIR)
for prev in sorted(Path("/kaggle/input").rglob("gen_*.jsonl")):
    dst = OUT / prev.parent.name / f"gen_prev_{prev.stem[4:]}.jsonl"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(prev, dst)
JOBS = vr.read_jsonl(BUNDLE / "jobs.jsonl")
print(BUNDLE, "|", len(JOBS), "jobs |", {d.name: len(vr.done_ids(d)) for d in OUT.glob("*")}, "answered already")
"""

VLM_RUN = """\
def run_model(m, blocks, hours, attempts=3):
    # One worker per model copy. Copies load one after the other: in the second dev run, one of two 4B copies
    # died while both were loading. A worker that dies is started again and resumes.
    out = OUT / m["name"].split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    n = max(1, N_GPUS // m["gpus"])
    end = time.time() + hours * 3600

    def start(w):
        gpus = range(w * m["gpus"], min((w + 1) * m["gpus"], N_GPUS))
        cmd = [sys.executable, "vlm_runner.py", "--bundle", str(BUNDLE), "--out", str(out), "--model", m["name"],
               "--worker", f"{w}/{n}", "--hours", f"{(end - time.time()) / 3600:.4f}",
               "--device-map", "cuda:0" if m["gpus"] == 1 else "auto",
               "--batch-h6", str(m.get("batch_h6", 24)), "--blocks", *blocks]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)), "TOKENIZERS_PARALLELISM": "false"}
        ready = out / f"meta_{w}.json"  # the runner writes this once its model is loaded
        ready.unlink(missing_ok=True)
        p = subprocess.Popen(cmd, env=env)
        while p.poll() is None and not ready.exists():
            time.sleep(1)
        return p

    procs, tries, todo = {}, dict.fromkeys(range(n), 0), list(range(n))
    while todo:
        w = todo.pop(0)
        tries[w] += 1
        procs[w] = start(w)
        while procs and not todo:
            for w, p in list(procs.items()):
                if p.poll() is None:
                    continue
                del procs[w]
                if p.returncode:
                    # Not raised: a failed notebook version could lose the answers already written.
                    note = (f"!!! {m['name']}: worker {w} died on attempt {tries[w]} with exit code {p.returncode} "
                            "(-9 usually means the machine ran out of memory)")
                    print(note, flush=True)
                    with (OUT / "failures.txt").open("a") as fh:
                        fh.write(note + "\\n")
                    if tries[w] < attempts and end - time.time() > 600:
                        todo.append(w)
            if procs and not todo:
                time.sleep(2)
    return out

N_GPUS = len(subprocess.check_output(["nvidia-smi", "-L"], text=True).strip().splitlines())
t0 = time.time()
(Path.home() / ".cache/torch/kernels").mkdir(parents=True, exist_ok=True)  # else both workers warn about it
from huggingface_hub import snapshot_download
for m in MODELS:
    left = TIME_BUDGET_H - (time.time() - t0) / 3600
    if left < 0.3:
        print("time budget reached before", m["name"])
        break
    snapshot_download(m["name"])  # once, before the workers start
    run_model(m, ["dev"] if STAGE == "dev" else m["blocks"], left - 0.1)
print(f"finished after {(time.time() - t0) / 3600:.2f} h")
"""

VLM_REPORT = """\
# Coverage, speed and format check. In the dev stage this also estimates the full run.
for m in MODELS:
    out = OUT / m["name"].split("/")[-1]
    rows = {r["id"]: r for p in out.glob("gen_*.jsonl") for r in vr.read_jsonl(p)}
    if not rows:
        continue
    workers = max(1, N_GPUS // m["gpus"])
    print("\\n" + m["name"], [json.loads(p.read_text())["dtype_used"] for p in out.glob("meta_*.json")])
    want = {j["id"] for j in JOBS if j["block"] in (["dev"] if STAGE == "dev" else m["blocks"])}
    lost = len(want - set(rows))
    print(f"  !!! {lost} of {len(want)} answers are missing; run again with this output as an input" if lost
          else f"  all {len(want)} answers are present")
    est = 0.0
    for kind in ("h3", "h6"):
        got = [r for i, r in rows.items() if i.startswith(kind)]
        if not got:
            continue
        sec = sum(r["sec"] for r in got) / len(got)
        full = sum(j["kind"] == kind and j["block"] in m["blocks"] for j in JOBS)
        est += full * sec / workers / 3600
        print(f"  {kind}: {len(got)} answers, {sec:.2f} s each per worker, "
              f"{sum('{' in r['text'] for r in got) / len(got):.1%} contain JSON, "
              f"{sum(r['capped'] for r in got) / len(got):.1%} hit the token limit")
    print(f"  full run at this speed: {est:.1f} h of session time")
    first = next(iter(rows.values()))
    print("  sample:", first["id"], "->", first["text"][:400])
"""

VLM_BATCH_CHECK = """\
# Dev only: does batching (left padding) change the answers? Greedy answers should mostly agree with batch size 1.
if STAGE == "dev":
    m = MODELS[0]
    ref = {r["id"]: r["text"] for p in (OUT / m["name"].split("/")[-1]).glob("gen_*.jsonl") for r in vr.read_jsonl(p)}
    some = [j for j in JOBS if j["block"] == "dev" and j["kind"] == "h3" and j["id"] in ref][:24]
    vlm, _ = vr.load_vlm(m["name"], "float16", "cuda:0", some[:1], vr.Images(BUNDLE))
    one = {j["id"]: vlm.generate([j], vr.Images(BUNDLE))[0]["text"] for j in some}
    last = lambda t: t.strip().splitlines()[-1] if t.strip() else ""
    same = [last(one[i]) == last(ref[i]) for i in one]
    print(f"same final answer with batch size 1: {sum(same)}/{len(same)}")
"""


def _cell(kind: str, source: str, idx: int) -> dict:
    cell = {"cell_type": kind, "id": f"cell-{idx:02d}", "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def build_notebook() -> dict:
    embed_src = EMBED_SRC.read_text(encoding="utf-8")
    sources = [
        ("markdown", INTRO),
        ("code", CONFIG),
        ("markdown", "Helper module, generated verbatim from the repo's `src/georl/perception/embed.py`.\n"),
        ("code", "%%writefile georl_embed.py\n" + embed_src),
        ("code", ENV_CHECK),
        ("code", RESUME),
        ("code", METADATA),
        ("code", MODEL),
        ("code", SMOKE),
        ("code", LOOP),
        ("code", SANITY),
    ]
    return _notebook(sources)


def build_vlm_notebook() -> dict:
    return _notebook([
        ("markdown", VLM_INTRO),
        ("code", VLM_CONFIG),
        ("markdown", "Runner, generated verbatim from the repo's `src/georl/vlm/runner.py`.\n"),
        ("code", "%%writefile vlm_runner.py\n" + RUNNER_SRC.read_text(encoding="utf-8")),
        ("code", VLM_SETUP),
        ("code", VLM_RESUME),
        ("code", VLM_RUN),
        ("code", VLM_REPORT),
        ("code", VLM_BATCH_CHECK),
    ])


def _notebook(sources: list[tuple[str, str]]) -> dict:
    return {
        "cells": [_cell(kind, src, i) for i, (kind, src) in enumerate(sources)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for path, nb in ((OUT, build_notebook()), (VLM_OUT, build_vlm_notebook())):
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
