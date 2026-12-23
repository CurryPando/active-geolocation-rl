"""Phase 3b: build the prompt bundle for the Kaggle VLM run (H3, H6).

    uv run python scripts/phase3b/build_bundle.py

Writes runs/phase3b/bundle/{jobs.jsonl,images.zip}, to upload to Kaggle as a PRIVATE dataset, and
runs/phase3b/jobs_meta.csv, which stays here: it holds the true locations and the reference guesses.
Rules: experiments/H3_belief_text/README.md and experiments/H6_hypotheses/README.md
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from georl.envs.mapillary_env import MapillaryWorld, make_e2
from georl.envs.pano_render import view_id
from georl.geo import haversine_km
from georl.splits import load_splits
from georl.vlm.probe import MAX_NEW, fuse, h3_prompt, h6_prompt, hypotheses

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "phase3b"
FUSION_FIT = ROOT / "runs" / "phase2" / "fusion_fit.json"
VIEWS = ROOT / "data" / "mapillary" / "views"
HEADS = (0, 1, 2)
STARTS = (0, 1, 2)
CONF_MIN = 0.33      # top-country probability of a "confident" first view (calibration-half median)
RIGHT_KM = 750.0
SWAP_MIN_KM = 2500.0


def fusion_params() -> tuple[float, float]:
    """Seed-mean of the Mapillary joint fit, as in Phases 2 and 3 (about 0.36, 0.90)."""
    fits = json.loads(FUSION_FIT.read_text(encoding="utf-8"))["seeds"].values()
    return tuple(float(np.mean([f["joint best β"][k] for f in fits])) for k in ("alpha", "beta"))


def beliefs(head: int, episodes: list[tuple[str, str, int]], alpha: float, beta: float) -> list[dict]:
    """One row per (block, loc, start): the views, the first view's belief, and the no-VLM reference guesses."""
    world = MapillaryWorld(head_seed=head, locations=sorted({loc for _, loc, _ in episodes}))
    env = make_e2(world, 40)
    out = []
    for block, loc, start in episodes:
        o = env.reset_to(loc, seed=int(loc) * 1000 + start)  # the baseline study's starts
        node = world.locations[loc].graph.nodes[o.node_id]
        vids = [view_id(o.node_id, (o.heading_deg + d) % 360, 1.0) for d in (0, 90, 180, 270)]
        logp = np.stack([np.asarray(world.logp[world.row[v]], np.float64) for v in vids])
        p1 = fuse(logp[:1], alpha, beta)
        hyps = hypotheses(p1, world.cells, world.cell_keys)
        km = float(haversine_km(node.lat, node.lon, hyps[0].lat, hyps[0].lon))
        dec, dec4 = world.cells[p1.argmax()], world.cells[fuse(logp, alpha, beta).argmax()]
        out.append({"block": block, "loc": loc, "start": start, "head": head, "vids": vids, "hyps": hyps,
                    "conf": hyps[0].prob, "wrong": km > RIGHT_KM, "true_lat": node.lat, "true_lon": node.lon,
                    "dec_lat": dec[0], "dec_lon": dec[1], "dec4_lat": dec4[0], "dec4_lon": dec4[1]})
    return out


def donors(rows: list[dict], rng: np.random.Generator) -> list[int]:
    """For each row, a random row of the same block at another location whose first point is far from its own."""
    lat, lon = (np.array([getattr(r["hyps"][0], a) for r in rows]) for a in ("lat", "lon"))
    block, loc = np.array([r["block"] for r in rows]), np.array([r["loc"] for r in rows])
    out = []
    for i in range(len(rows)):
        ok = (block == block[i]) & (loc != loc[i]) & (haversine_km(lat[i], lon[i], lat, lon) >= SWAP_MIN_KM)
        out.append(int(rng.choice(np.flatnonzero(ok))))
    return out


def make_jobs(rows: list[dict], head: int, rng: np.random.Generator) -> tuple[list[dict], list[dict]]:
    """(jobs for Kaggle, private metadata) for one head seed. The `image` arm does not depend on the head."""
    jobs, meta = [], []

    def add(r, kind, arm, group, images, prompt, ref):
        # The hash keeps answers to an older wording from being reused when a run resumes.
        tag = hashlib.sha256(json.dumps([images, prompt]).encode()).hexdigest()[:8]
        jid = f"{kind}-{r['loc']}-{r['start']}-{arm}" + ("" if arm == "image" else f"-s{head}") + f"-{tag}"
        jobs.append({"id": jid, "block": r["block"], "kind": kind, "images": [f"{v}.jpg" for v in images],
                     "prompt": prompt, "max_new": MAX_NEW[kind]})
        keep = ("block", "loc", "start", "conf", "true_lat", "true_lon", "dec_lat", "dec_lon", "dec4_lat", "dec4_lon")
        meta.append({"id": jid, "kind": kind, "arm": arm, "group": group, "head": -1 if arm == "image" else head,
                     **{k: r[k] for k in keep}, "ref_lat": ref.lat, "ref_lon": ref.lon})

    for r, d in zip(rows, donors(rows, rng)):
        hyps, other = r["hyps"], rows[d]["hyps"]
        if head == HEADS[0]:
            add(r, "h3", "image", "all", r["vids"][:1], h3_prompt("image"), hyps[0])
        add(r, "h3", "belief", "all", r["vids"][:1], h3_prompt("belief", hyps), hyps[0])
        add(r, "h3", "swap", "all", r["vids"][:1], h3_prompt("swap", other), other[0])  # ref = the swapped-in point
        add(r, "h3", "text", "all", [], h3_prompt("text", hyps), hyps[0])

    for block in dict.fromkeys(r["block"] for r in rows):
        sure = [r for r in rows if r["block"] == block and r["conf"] >= CONF_MIN]
        bad, good = [r for r in sure if r["wrong"]], [r for r in sure if not r["wrong"]]
        good = [good[i] for i in sorted(rng.permutation(len(good))[: len(bad)])]
        for group, rs in (("deceptive", bad), ("right", good)):
            for r in rs:
                for arm in ("top1", "list", "hyp"):
                    add(r, "h6", arm, group, r["vids"], h6_prompt(arm, r["hyps"]), r["hyps"][0])
    return jobs, meta


def main() -> None:
    sp = load_splits()
    episodes = [("dev", loc, 0) for loc in sp["val"]]
    episodes += [(str(s), loc, s) for s in STARTS for loc in sorted(sp["eval"] + sp["test"])]
    alpha, beta = fusion_params()
    jobs, meta = [], []
    for head in HEADS:
        j, m = make_jobs(beliefs(head, episodes, alpha, beta), head, np.random.default_rng(head))
        jobs, meta = jobs + j, meta + m
    # Interleave each block's jobs, so a run cut short is a random part of the block, not one head or arm.
    order = np.random.default_rng(0).permutation(len(jobs))
    jobs = [jobs[i] for i in order]

    out = RUNS / "bundle"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "jobs.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
    loc_of = {m_["id"]: m_["loc"] for m_ in meta}
    want: dict[str, set[str]] = {}
    for j in jobs:
        want.setdefault(loc_of[j["id"]], set()).update(j["images"])
    with zipfile.ZipFile(out / "images.zip", "w", zipfile.ZIP_STORED) as dst:
        for loc in sorted(want):
            with zipfile.ZipFile(VIEWS / f"{loc}.zip") as src:
                for name in sorted(want[loc]):
                    dst.writestr(name, src.read(name))
    df = pd.DataFrame(meta)
    df.to_csv(RUNS / "jobs_meta.csv", index=False)
    print(df.groupby(["block", "kind", "group"]).id.count().unstack([1, 2]).to_string())
    print(f"alpha {alpha:.3f}, beta {beta:.3f}; {len(jobs)} jobs, {sum(map(len, want.values()))} images, "
          f"{(out / 'images.zip').stat().st_size / 1e6:.0f} MB -> {out}")


if __name__ == "__main__":
    main()
