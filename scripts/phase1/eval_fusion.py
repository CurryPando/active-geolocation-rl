"""Phase 1 step 3: H2 belief-fusion study (β sweep), calibration vs number of views.

    uv run python scripts/phase1/eval_fusion.py [--seeds 0 1 2] [--views 8] [--radius-km 2]

Each test episode set (same-sequence, cross-sequence) is split in half by *spatial
component* (episodes linked when any of their views share a 0.1° grid cell), so the
calibration and evaluation halves share no images and no neighbourhood. α (and β for
`best`) are fit on the calibration half; every metric is reported on the evaluation
half, with 95% bootstrap CIs that resample whole components.

History: the pre-registered plan fit on the train-side validation split, but that split
is far easier than OSV-5M test, so parameters fit there do not transfer (they are still
recorded in fusion_results.json). A first re-run split by anchor sequence, which leaked
672 shared images between the cross-sequence halves (docs/reviews/Phase0_1_critique.md, point 3).

Writes experiments/H2_fusion/results.md and calibration_vs_views.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, DEVICE, EXP, RUN, SEEDS, VAL_FRAC, dump, labels_for, load_head  # noqa: E402

from georl.decoders import batch_decode, cell_score_matrix  # noqa: E402
from georl.geo import haversine_km  # noqa: E402
from georl.perception.calibration import ece, golden_min, log_softmax  # noqa: E402
from georl.perception.cell_head import predict_logits  # noqa: E402
from georl.perception.geocells import GeoCells  # noqa: E402
from georl.perception.multiview import build_episodes, pooled_log_probs, spatial_components  # noqa: E402
from georl.perception.osv5m import load_split, sequence_val_mask  # noqa: E402
from georl.rewards.score import geoguessr_score  # noqa: E402

FIXED_BETAS = {"tempered": 0.0, "sublinear 0.25": 0.25, "sublinear 0.5": 0.5, "sublinear 0.75": 0.75, "average": 1.0}
BETA_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
ECE_SLACK = 0.03
GRID_DEG = 0.1
N_BOOT = 1000
MODES = ("same_sequence", "cross_sequence")


class EpisodeSet:
    """Per-view log-probs (E, T, C) float32 for one episode set, plus truth."""

    def __init__(self, emb, meta, episodes, cells, model):
        uniq, inv = np.unique(episodes, return_inverse=True)
        lp = log_softmax(predict_logits(model, emb[uniq], device=DEVICE)).astype(np.float32)
        self.v = lp[inv.reshape(episodes.shape)]
        a = episodes[:, 0]
        self.y = labels_for(cells, meta.iloc[a])
        self.true = meta[["latitude", "longitude"]].to_numpy()[a]

    def subset(self, mask: np.ndarray) -> "EpisodeSet":
        out = object.__new__(EpisodeSet)
        out.v, out.y, out.true = self.v[mask], self.y[mask], self.true[mask]
        return out

    def fused(self, alpha: float, beta: float, chunk: int = 256, upto: int | None = None):
        for s in range(0, len(self.v), chunk):
            yield s, pooled_log_probs(self.v[s : s + chunk, :upto], alpha, beta)

    def nll(self, alpha: float, beta: float, upto: int | None = None) -> float:
        """Mean true-cell NLL over episodes and over views 1..upto (all views by default)."""
        tot, n = 0.0, 0
        for s, f in self.fused(alpha, beta, upto=upto):
            y = self.y[s : s + len(f)]
            tot += -f[np.arange(len(f)), :, y].sum()
            n += f.shape[0] * f.shape[1]
        return float(tot / n)

    def per_episode(self, alpha, beta, cells, S) -> dict[str, np.ndarray]:
        """(E, T) arrays: true-cell NLL, top-1 confidence, top-1 correct, score with each decoder."""
        E, T, _ = self.v.shape
        out = {k: np.zeros((E, T)) for k in ("nll", "conf", "corr", "score", "score_argmax")}
        for s, f in self.fused(alpha, beta):
            n, y = len(f), self.y[s : s + len(f)]
            out["nll"][s : s + n] = -f[np.arange(n), :, y]
            p = np.exp(f).astype(np.float32)
            out["conf"][s : s + n] = p.max(-1)
            out["corr"][s : s + n] = p.argmax(-1) == y[:, None]
            tr = self.true[s : s + n]
            for key, idx in (("score", batch_decode(p.reshape(n * T, -1), S).reshape(n, T)), ("score_argmax", p.argmax(-1))):
                d = haversine_km(cells.centers[idx, 0], cells.centers[idx, 1], tr[:, None, 0], tr[:, None, 1])
                out[key][s : s + n] = geoguessr_score(d)
        return out


def summarize_views(ep: dict[str, np.ndarray]) -> dict[str, list]:
    T = ep["conf"].shape[1]
    return {
        "nll": ep["nll"].mean(0).tolist(),
        "ece": [ece(ep["conf"][:, t], ep["corr"][:, t]) for t in range(T)],
        "gap": (ep["conf"].mean(0) - ep["corr"].mean(0)).tolist(),  # signed: > 0 overconfident, < 0 underconfident
        "top1": ep["corr"].mean(0).tolist(),
        "score": ep["score"].mean(0).tolist(),
        "score_argmax": ep["score_argmax"].mean(0).tolist(),
    }


def contrast_stats(ep: dict[str, np.ndarray]) -> dict[str, float]:
    """Last view vs first view, and decoder gap at both ends."""
    return {
        "d_ece": ece(ep["conf"][:, -1], ep["corr"][:, -1]) - ece(ep["conf"][:, 0], ep["corr"][:, 0]),
        "d_nll": ep["nll"][:, -1].mean() - ep["nll"][:, 0].mean(),
        "argmax_gain": ep["score_argmax"][:, -1].mean() - ep["score_argmax"][:, 0].mean(),
        "es_minus_argmax_t1": ep["score"][:, 0].mean() - ep["score_argmax"][:, 0].mean(),
        "es_minus_argmax_tT": ep["score"][:, -1].mean() - ep["score_argmax"][:, -1].mean(),
    }


def bootstrap(ep: dict[str, np.ndarray], comp: np.ndarray, seed: int = 0) -> dict[str, list[float]]:
    """(estimate, low, high) for each contrast, resampling whole spatial components."""
    groups = [np.flatnonzero(comp == c) for c in np.unique(comp)]
    rng = np.random.default_rng(seed)
    est = contrast_stats(ep)
    boots = {k: [] for k in est}
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for k, v in contrast_stats({key: a[idx] for key, a in ep.items()}).items():
            boots[k].append(v)
    return {k: [float(est[k]), *np.quantile(boots[k], [0.025, 0.975]).tolist()] for k in est}


def fit_alpha(es: EpisodeSet, beta: float, upto: int | None = None) -> float:
    return float(np.exp(golden_min(lambda la: es.nll(np.exp(la), beta, upto), np.log(0.02), np.log(5.0), tol=1e-2)))


def fit_rules(es: EpisodeSet) -> dict[str, tuple[float, float]]:
    """product: single-view temperature (fit on view 1 only), β = 0. Others: α fit over all views."""
    rules = {"product": (fit_alpha(es, 0.0, upto=1), 0.0)}
    for name, b in FIXED_BETAS.items():
        rules[name] = (fit_alpha(es, b), b)
    grid = {b: fit_alpha(es, b) for b in BETA_GRID}
    b_best = min(grid, key=lambda b: es.nll(grid[b], b))
    rules["best"] = (grid[b_best], float(b_best))
    return rules


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--radius-km", type=float, default=2.0)
    ap.add_argument("--max-episodes", type=int, default=3000)
    args = ap.parse_args()

    cells = GeoCells.load(RUN / "cells.json")
    S = cell_score_matrix(cells.centers)

    tr_emb, tr_meta = load_split(DATA, "train")
    val = sequence_val_mask(tr_meta.sequence.values, VAL_FRAC)
    va_emb, va_meta = tr_emb[val], tr_meta[val].reset_index(drop=True)
    del tr_emb, tr_meta
    te_emb, te_meta = load_split(DATA, "test")

    kw = dict(n_views=args.views, radius_km=args.radius_km, max_episodes=args.max_episodes)
    ep = {"val": build_episodes(va_meta.latitude, va_meta.longitude, va_meta.sequence, mode="same_sequence", **kw)}
    split, comps = {}, {}
    for mode in MODES:
        ep[mode] = build_episodes(te_meta.latitude, te_meta.longitude, te_meta.sequence, mode=mode, **kw)
        comps[mode] = spatial_components(ep[mode], te_meta.latitude.values, te_meta.longitude.values, GRID_DEG)
        split[mode] = sequence_val_mask(comps[mode].astype(str), 0.5, salt="h2-calib")
        shared = np.intersect1d(ep[mode][split[mode]].ravel(), ep[mode][~split[mode]].ravel())
        assert len(shared) == 0, f"{mode}: calibration and evaluation halves share {len(shared)} images"
    print({k: len(v) for k, v in ep.items()})

    res = {
        "episodes": {k: len(v) for k, v in ep.items()},
        "views": args.views,
        "radius_km": args.radius_km,
        "split": {m: {"components": int(len(np.unique(comps[m]))), "calib": int(split[m].sum()), "eval": int((~split[m]).sum())} for m in MODES},
        "anchor_countries": {m: te_meta.country.iloc[ep[m][:, 0]].value_counts(normalize=True).head(8).round(3).to_dict() for m in MODES},
        "seeds": {},
    }
    for seed in args.seeds:
        model, ck = load_head(seed, len(cells))
        sets = {"val": EpisodeSet(va_emb, va_meta, ep["val"], cells, model)}
        rs = {"rules_valfit": {k: list(v) for k, v in fit_rules(sets["val"]).items()}, "rules": {}}
        for mode in MODES:
            full = EpisodeSet(te_emb, te_meta, ep[mode], cells, model)
            rules = fit_rules(full.subset(split[mode]))
            print(f"seed {seed} {mode}: {rules}")
            rs["rules"][mode] = {k: list(v) for k, v in rules.items()}
            ev, ev_comp = full.subset(~split[mode]), comps[mode][~split[mode]]
            rs[mode] = {}
            for name, (a, b) in rules.items():
                per_ep = ev.per_episode(a, b, cells, S)
                rs[mode][name] = summarize_views(per_ep) | {"ci": bootstrap(per_ep, ev_comp, seed)}
        res["seeds"][seed] = rs
    dump(res, RUN / "fusion_results.json")
    write_report(res)


def _mean_over_seeds(res, mode, rule, metric) -> np.ndarray:
    return np.mean([res["seeds"][s][mode][rule][metric] for s in res["seeds"]], axis=0)


def _ci(x, fmt="{:+.3f}") -> str:
    return f"{fmt.format(x[0])} [{fmt.format(x[1])}, {fmt.format(x[2])}]"


def write_report(res: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = list(res["seeds"])
    rules = list(res["seeds"][seeds[0]]["rules"]["same_sequence"])
    T = res["views"]
    sp = res["split"]
    lines = [
        "# H2 results (written by `scripts/phase1/eval_fusion.py`)", "",
        f"Episodes: {res['episodes']}; {T} views within {res['radius_km']} km of the anchor.",
        f"Calibration/evaluation split by spatial component (views sharing a {GRID_DEG}° grid cell are linked; no shared images): "
        + "; ".join(f"{m} {sp[m]['components']} components, {sp[m]['calib']} calib / {sp[m]['eval']} eval episodes" for m in MODES) + ".",
        f"Metrics: evaluation half, averaged over seeds {seeds}. CIs: 95% bootstrap over spatial components, {N_BOOT} resamples.", "",
        "**Selection bias:** episodes need ≥ 8 test images within 2 km, which picks unusual dense clusters. Anchor countries: "
        + "; ".join(f"{m}: " + ", ".join(f"{c} {100 * v:.1f}%" for c, v in res["anchor_countries"][m].items()) for m in MODES)
        + ". The full test set is US 11.4%, RU 7.1%, AU 5.3%, BR 5.0%. Single-view scores here (~2200–2700) are far below the full test set (3596).", "",
        f"Pass = ECE(t={T}) ≤ ECE(t=1) + {ECE_SLACK} and NLL(t={T}) ≤ NLL(t=1) (kill criterion in README.md), on the seed mean.",
        "Gap = mean top-1 confidence − top-1 accuracy (> 0 overconfident, < 0 underconfident).", "",
    ]
    lines += ["## Fitted parameters (α, β), seed 0", "", "| Rule | same_sequence calib | cross_sequence calib | train-side val (reference) |",
              "|---|---|---|---|"]
    r0 = res["seeds"][seeds[0]]
    fmt = lambda ab: f"α={ab[0]:.3f}, β={ab[1]:.2f}"  # noqa: E731
    for r in rules:
        lines.append(f"| {r} | {fmt(r0['rules']['same_sequence'][r])} | {fmt(r0['rules']['cross_sequence'][r])} | {fmt(r0['rules_valfit'][r])} |")
    for mode in MODES:
        lines += ["", f"## {mode}", "",
                  f"| Rule | NLL t=1 → t={T} | Mean NLL | ECE t=1 → t={T} | Max ECE | Gap t=1 → t={T} | Cell top-1 t=1 → t={T} | "
                  f"Score, expected-score D | Score, argmax | Pass |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rules:
            n, e, g, a, sc, sa = (np.asarray(_mean_over_seeds(res, mode, r, m)) for m in ("nll", "ece", "gap", "top1", "score", "score_argmax"))
            ok = e[-1] <= e[0] + ECE_SLACK and n[-1] <= n[0]
            lines.append(f"| {r} | {n[0]:.3f} → {n[-1]:.3f} | {n.mean():.3f} | {e[0]:.3f} → {e[-1]:.3f} | {e.max():.3f} | "
                         f"{g[0]:+.3f} → {g[-1]:+.3f} | {100 * a[0]:.1f} → {100 * a[-1]:.1f} | {sc[0]:.0f} → {sc[-1]:.0f} | "
                         f"{sa[0]:.0f} → {sa[-1]:.0f} | {'✅' if ok else '❌'} |")
        lines += ["", f"### {mode}: per-seed contrasts with 95% CIs", "",
                  f"| Rule | Seed | ΔECE (t={T} − t=1) | ΔNLL (t={T} − t=1) | Expected-score − argmax, t=1 | Expected-score − argmax, t={T} |",
                  "|---|---|---|---|---|---|"]
        for r in rules:
            for s in seeds:
                c = res["seeds"][s][mode][r]["ci"]
                lines.append(f"| {r} | {s} | {_ci(c['d_ece'])} | {_ci(c['d_nll'])} | {_ci(c['es_minus_argmax_t1'], '{:+.0f}')} | "
                             f"{_ci(c['es_minus_argmax_tT'], '{:+.0f}')} |")
        lines += ["", f"Argmax score gain t=1 → t={T} (identical for every rule; argmax ranking does not depend on α, β): "
                  + "; ".join(f"seed {s} {_ci(res['seeds'][s][mode][rules[0]]['ci']['argmax_gain'], '{:+.0f}')}" for s in seeds)]
    (EXP / "H2_fusion" / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 4, figsize=(19, 8), sharex=True)
    t = np.arange(1, T + 1)
    panels = (("nll", "true-cell NLL"), ("ece", "top-1 ECE"), ("gap", "confidence − accuracy (signed)"),
              ("score", "mean score: expected-score D (solid) vs argmax (dashed)"))
    for i, mode in enumerate(MODES):
        for j, (metric, label) in enumerate(panels):
            ax = axes[i, j]
            for r in rules:
                ax.plot(t, _mean_over_seeds(res, mode, r, metric), marker="o", ms=3, label=r)
            if metric == "score":
                ax.plot(t, _mean_over_seeds(res, mode, rules[0], "score_argmax"), "k--", lw=2, label="argmax (any rule)")
            if metric == "gap":
                ax.axhline(0, color="k", lw=0.8)
            ax.set_title(f"{mode}: {label}", fontsize=9)
            ax.set_xlabel("views t")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    axes[0, 3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(EXP / "H2_fusion" / "calibration_vs_views.png", dpi=110)


if __name__ == "__main__":
    main()
