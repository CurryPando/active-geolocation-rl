"""Phase 1 step 2: static single-view evaluation on OSV-5M test. Produces B1 and H1.

    uv run python scripts/phase1/eval_static.py [--seeds 0 1 2]

- B1: the cell head as a static geolocator (argmax and expected-score decoding),
  plus a like-for-like comparison with B0 (StreetCLIP 1-NN) on B0's 20k queries.
- H1: expected-score minus argmax, paired per image, cluster bootstrap by sequence,
  on all images and on the multimodal subset (top-1 prob < 0.5).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, DEVICE, EXP, RUN, SEEDS, dump, labels_for, load_head  # noqa: E402

from georl.decoders import batch_decode, cell_score_matrix  # noqa: E402
from georl.eval.metrics import ACC_THRESHOLDS_KM, cluster_bootstrap_ci  # noqa: E402
from georl.geo import haversine_km  # noqa: E402
from georl.perception.calibration import ece, log_softmax  # noqa: E402
from georl.perception.cell_head import iter_logits  # noqa: E402
from georl.perception.geocells import GeoCells  # noqa: E402
from georl.perception.osv5m import load_split  # noqa: E402
from georl.rewards.score import geoguessr_score  # noqa: E402

B0_QUERIES, MULTIMODAL_P = 20_000, 0.5


def b0_knn(test_emb, test_meta, q: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    """B0 predictions (lat, lon, country) for the queries: cosine 1-NN in train, other sequences only. Cached."""
    cache = RUN / "b0_knn.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        if np.array_equal(d["q"], q):
            return d["pred"]
    import torch

    tr_emb, tr_meta = load_split(DATA, "train", ["id", "latitude", "longitude", "country", "sequence"])
    dt = torch.float16 if DEVICE == "cuda" else torch.float32
    qx = torch.from_numpy(test_emb[q]).to(DEVICE, dt)
    k = 8
    best_s, best_i = [], []
    for s in range(0, len(tr_emb), chunk):
        r = torch.from_numpy(tr_emb[s : s + chunk]).to(DEVICE, dt)
        top = (qx @ r.T).topk(k, dim=1)
        best_s.append(top.values.float().cpu().numpy())
        best_i.append(top.indices.cpu().numpy() + s)
        print(f"  b0 knn: {s + len(r):,}/{len(tr_emb):,}", flush=True)
    sc, ix = np.concatenate(best_s, 1), np.concatenate(best_i, 1)
    order = np.argsort(-sc, axis=1)
    ix = np.take_along_axis(ix, order, 1)
    ok = tr_meta.sequence.to_numpy(dtype=object)[ix] != test_meta.sequence.to_numpy(dtype=object)[q][:, None]
    nn = ix[np.arange(len(ix)), ok.argmax(1)]
    pred = np.c_[tr_meta.latitude.values[nn], tr_meta.longitude.values[nn], tr_meta.country.to_numpy(dtype=object)[nn]]
    np.savez(cache, q=q, pred=pred)
    return pred


def geo_metrics(d_km: np.ndarray, clusters, pred_country=None, true_country=None) -> dict:
    s = geoguessr_score(d_km)
    m, lo, hi = cluster_bootstrap_ci(s, clusters, n_boot=2000)
    out = {"n": int(len(d_km)), "score": m, "score_ci95": [lo, hi], "median_km": float(np.median(d_km))}
    for t in ACC_THRESHOLDS_KM:
        out[f"acc@{t}km"] = float(np.mean(d_km <= t))
    if pred_country is not None:
        out["country_acc"] = float(np.mean(np.asarray(pred_country) == np.asarray(true_country)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = ap.parse_args()

    cells = GeoCells.load(RUN / "cells.json")
    S = cell_score_matrix(cells.centers)
    cc = cells.countries
    emb, meta = load_split(DATA, "test")
    y = labels_for(cells, meta)
    true = meta[["latitude", "longitude"]].to_numpy()
    seq = meta.sequence.values
    print(f"test: {len(emb):,} images, {len(cells)} cells")

    out = {"n_test": len(emb), "seeds": {}}
    q = np.random.default_rng(0).choice(len(emb), size=B0_QUERIES, replace=False)  # B0's exact query draw
    for seed in args.seeds:
        model, ck = load_head(seed, len(cells))
        w = ck["temp_scale"]
        idx = {"argmax": [], "expected_score": []}
        top1p, nll = [], []
        start = 0
        for logits in iter_logits(model, emb, device=DEVICE):
            lp = log_softmax(w * logits)
            p = np.exp(lp)
            top1p.append(p.max(1))
            nll.append(-lp[np.arange(len(lp)), y[start : start + len(lp)]])
            for k in idx:
                idx[k].append(batch_decode(p, S, k))
            start += len(lp)
        top1p, nll = np.concatenate(top1p), np.concatenate(nll)
        idx = {k: np.concatenate(v) for k, v in idx.items()}
        d = {k: haversine_km(cells.centers[v, 0], cells.centers[v, 1], true[:, 0], true[:, 1]) for k, v in idx.items()}
        np.savez(RUN / f"static_s{seed}.npz", top1p=top1p, nll=nll, **{f"idx_{k}": v for k, v in idx.items()})

        r = {"temp_scale": w, "cell_top1": float((idx["argmax"] == y).mean()), "true_cell_nll": float(nll.mean()),
             "ece": ece(top1p, idx["argmax"] == y), "multimodal_frac": float((top1p < MULTIMODAL_P).mean())}
        for k in idx:
            r[k] = geo_metrics(d[k], seq, cc[idx[k]], meta.country.values)
            r[f"{k}_b0subset"] = geo_metrics(d[k][q], seq[q], cc[idx[k][q]], meta.country.values[q])
        diff = geoguessr_score(d["expected_score"]) - geoguessr_score(d["argmax"])
        mm = top1p < MULTIMODAL_P
        r["h1_diff_all"] = list(cluster_bootstrap_ci(diff, seq, n_boot=2000))
        r["h1_diff_multimodal"] = list(cluster_bootstrap_ci(diff[mm], seq[mm], n_boot=2000))
        r["h1_diff_unimodal"] = list(cluster_bootstrap_ci(diff[~mm], seq[~mm], n_boot=2000))
        r["decoders_disagree_frac"] = float((idx["argmax"] != idx["expected_score"]).mean())
        out["seeds"][seed] = r
        print(f"seed {seed}: ES {r['expected_score']['score']:.1f} vs argmax {r['argmax']['score']:.1f}; diff {r['h1_diff_all']}")

    pred = b0_knn(emb, meta, q)
    d0 = haversine_km(pred[:, 0].astype(float), pred[:, 1].astype(float), true[q, 0], true[q, 1])
    out["b0_b0subset"] = geo_metrics(d0, seq[q], pred[:, 2], meta.country.values[q])
    dump(out, RUN / "static_results.json")
    write_reports(out)


def _fmt_ci(x) -> str:
    return f"{x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]"


def _row(name: str, m: dict) -> str:
    acc = " | ".join(f"{100 * m[f'acc@{t}km']:.1f}" for t in ACC_THRESHOLDS_KM)
    ca = f"{100 * m['country_acc']:.1f}" if "country_acc" in m else "—"
    return f"| {name} | {m['score']:.0f} [{m['score_ci95'][0]:.0f}, {m['score_ci95'][1]:.0f}] | {m['median_km']:.0f} | {acc} | {ca} |"


def write_reports(out: dict) -> None:
    hdr = "| Model | Score [95% CI] | Median km | @1 | @25 | @200 | @750 | @2500 | Country % |\n|---|---|---|---|---|---|---|---|---|"
    seeds = out["seeds"]
    lines = ["# B1 results (written by `scripts/phase1/eval_static.py`)", "",
             f"OSV-5M test, {out['n_test']:,} images. Score CIs: cluster bootstrap over sequences. Accuracies in %.", "",
             "## Full test set", "", hdr]
    for s, r in seeds.items():
        lines += [_row(f"B1 s{s} argmax", r["argmax"]), _row(f"B1 s{s} expected-score", r["expected_score"])]
    lines += ["", "## Like-for-like with B0 (B0's 20k query draw, `rng(0)`)", "", hdr, _row("B0 1-NN (recomputed)", out["b0_b0subset"])]
    for s, r in seeds.items():
        lines += [_row(f"B1 s{s} argmax", r["argmax_b0subset"]), _row(f"B1 s{s} expected-score", r["expected_score_b0subset"])]
    lines += ["", "## Cell-level calibration (single view, after temperature scaling)", "",
              "| Seed | Temp scale w | Cell top-1 % | True-cell NLL | ECE |", "|---|---|---|---|---|"]
    for s, r in seeds.items():
        lines.append(f"| {s} | {r['temp_scale']:.3f} | {100 * r['cell_top1']:.2f} | {r['true_cell_nll']:.3f} | {r['ece']:.4f} |")
    (EXP / "B1_cell_head" / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["# H1 results (written by `scripts/phase1/eval_static.py`)", "",
             "Expected-score minus argmax, mean GeoGuessr score per image, 95% cluster-bootstrap CI over sequences.", "",
             f"Multimodal = calibrated top-1 cell probability < {MULTIMODAL_P}.", "",
             "| Seed | All images | Multimodal | Unimodal | Multimodal share | Decoders disagree |", "|---|---|---|---|---|---|"]
    for s, r in seeds.items():
        lines.append(f"| {s} | {_fmt_ci(r['h1_diff_all'])} | {_fmt_ci(r['h1_diff_multimodal'])} | {_fmt_ci(r['h1_diff_unimodal'])} | "
                     f"{100 * r['multimodal_frac']:.1f}% | {100 * r['decoders_disagree_frac']:.1f}% |")
    (EXP / "H1_decoder" / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
