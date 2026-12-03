"""Phase 1 step 3: H2 belief-fusion study (β sweep), calibration vs number of views.

    uv run python scripts/phase1/eval_fusion.py [--seeds 0 1 2] [--views 8] [--radius-km 2]

Each test episode set (same-sequence, cross-sequence) is split in half by the anchor's
sequence. α (and β for `best`) are fit on the calibration half and every metric is
reported on the evaluation half. Fitting on the train-side validation split was the
pre-registered plan, but H1 showed that split is far easier than OSV-5M test
(geographic shift), so parameters fit there do not transfer. The validation-fit
parameters are still recorded in fusion_results.json for reference.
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
from georl.perception.multiview import build_episodes, pooled_log_probs  # noqa: E402
from georl.perception.osv5m import load_split, sequence_val_mask  # noqa: E402
from georl.rewards.score import geoguessr_score  # noqa: E402

FIXED_BETAS = {"tempered": 0.0, "sublinear 0.25": 0.25, "sublinear 0.5": 0.5, "sublinear 0.75": 0.75, "average": 1.0}
BETA_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
ECE_SLACK = 0.03


class EpisodeSet:
    """Per-view log-probs (E, T, C) float32 for one episode set, plus truth."""

    def __init__(self, emb, meta, episodes, cells, model):
        uniq, inv = np.unique(episodes, return_inverse=True)
        lp = log_softmax(predict_logits(model, emb[uniq], device=DEVICE)).astype(np.float32)
        self.v = lp[inv.reshape(episodes.shape)]
        a = episodes[:, 0]
        self.y = labels_for(cells, meta.iloc[a])
        self.true = meta[["latitude", "longitude"]].to_numpy()[a]
        self.anchor_seq = meta.sequence.to_numpy(dtype=object)[a]

    def subset(self, mask: np.ndarray) -> "EpisodeSet":
        out = object.__new__(EpisodeSet)
        out.v, out.y, out.true, out.anchor_seq = self.v[mask], self.y[mask], self.true[mask], self.anchor_seq[mask]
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

    def per_view_metrics(self, alpha, beta, cells, S) -> dict[str, np.ndarray]:
        E, T, _ = self.v.shape
        nll, conf, corr, score, score_arg = (np.zeros((E, T)) for _ in range(5))
        for s, f in self.fused(alpha, beta):
            n, y = len(f), self.y[s : s + len(f)]
            nll[s : s + n] = -f[np.arange(n), :, y]
            p = np.exp(f).astype(np.float32)
            conf[s : s + n] = p.max(-1)
            corr[s : s + n] = p.argmax(-1) == y[:, None]
            tr = self.true[s : s + n]
            for out, idx in ((score, batch_decode(p.reshape(n * T, -1), S).reshape(n, T)), (score_arg, p.argmax(-1))):
                d = haversine_km(cells.centers[idx, 0], cells.centers[idx, 1], tr[:, None, 0], tr[:, None, 1])
                out[s : s + n] = geoguessr_score(d)
        return {
            "nll": nll.mean(0),
            "ece": np.array([ece(conf[:, t], corr[:, t]) for t in range(T)]),
            "top1": corr.mean(0),
            "score": score.mean(0),
            "score_argmax": score_arg.mean(0),
        }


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
    ep = {
        "val": build_episodes(va_meta.latitude, va_meta.longitude, va_meta.sequence, mode="same_sequence", **kw),
        "same_sequence": build_episodes(te_meta.latitude, te_meta.longitude, te_meta.sequence, mode="same_sequence", **kw),
        "cross_sequence": build_episodes(te_meta.latitude, te_meta.longitude, te_meta.sequence, mode="cross_sequence", **kw),
    }
    print({k: len(v) for k, v in ep.items()})

    res = {"episodes": {k: len(v) for k, v in ep.items()}, "views": args.views, "radius_km": args.radius_km, "seeds": {}}
    for seed in args.seeds:
        model, ck = load_head(seed, len(cells))
        sets = {"val": EpisodeSet(va_emb, va_meta, ep["val"], cells, model)}
        for k in ("same_sequence", "cross_sequence"):
            sets[k] = EpisodeSet(te_emb, te_meta, ep[k], cells, model)

        rs = {"rules_valfit": {k: list(v) for k, v in fit_rules(sets["val"]).items()}, "rules": {}}
        for mode in ("same_sequence", "cross_sequence"):
            calib = sequence_val_mask(sets[mode].anchor_seq, 0.5, salt="h2-calib")
            rules = fit_rules(sets[mode].subset(calib))
            print(f"seed {seed} {mode}: {rules}")
            rs["rules"][mode] = {k: list(v) for k, v in rules.items()}
            ev = sets[mode].subset(~calib)
            rs[f"n_eval_{mode}"] = len(ev.y)
            rs[mode] = {name: {m: v.tolist() for m, v in ev.per_view_metrics(a, b, cells, S).items()}
                        for name, (a, b) in rules.items()}
        res["seeds"][seed] = rs
    dump(res, RUN / "fusion_results.json")
    write_report(res)


def _mean_over_seeds(res, mode, rule, metric) -> np.ndarray:
    return np.mean([res["seeds"][s][mode][rule][metric] for s in res["seeds"]], axis=0)


def write_report(res: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = list(res["seeds"])
    rules = list(res["seeds"][seeds[0]]["rules"]["same_sequence"])
    T = res["views"]
    lines = ["# H2 results (written by `scripts/phase1/eval_fusion.py`)", "",
             f"Episodes: {res['episodes']}; {T} views within {res['radius_km']} km of the anchor. "
             f"Parameters fit on the calibration half of each test set; metrics on the evaluation half "
             f"(n = {res['seeds'][seeds[0]]['n_eval_same_sequence']} same-sequence, {res['seeds'][seeds[0]]['n_eval_cross_sequence']} cross-sequence episodes). "
             f"Metrics averaged over seeds {seeds}.", "",
             f"Pass = ECE(t={T}) ≤ ECE(t=1) + {ECE_SLACK} and NLL(t={T}) ≤ NLL(t=1) (kill criterion in README.md).", ""]
    lines += ["## Fitted parameters (α, β), seed 0", "", "| Rule | same_sequence calib | cross_sequence calib | train-side val (reference) |",
              "|---|---|---|---|"]
    r0 = res["seeds"][seeds[0]]
    fmt = lambda ab: f"α={ab[0]:.3f}, β={ab[1]:.2f}"  # noqa: E731
    for r in rules:
        lines.append(f"| {r} | {fmt(r0['rules']['same_sequence'][r])} | {fmt(r0['rules']['cross_sequence'][r])} | {fmt(r0['rules_valfit'][r])} |")
    for mode in ("same_sequence", "cross_sequence"):
        lines += ["", f"## {mode}", "",
                  f"| Rule | NLL t=1 | NLL t={T} | Mean NLL over t | ECE t=1 | ECE t={T} | Max ECE over t | Cell top-1 t=1 → t={T} | "
                  f"Score, expected-score D, t=1 → t={T} | Score, argmax, t=1 → t={T} | Pass |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rules:
            n, e, a, sc, sa = (_mean_over_seeds(res, mode, r, m) for m in ("nll", "ece", "top1", "score", "score_argmax"))
            ok = e[-1] <= e[0] + ECE_SLACK and n[-1] <= n[0]
            lines.append(f"| {r} | {n[0]:.3f} | {n[-1]:.3f} | {n.mean():.3f} | {e[0]:.3f} | {e[-1]:.3f} | {e.max():.3f} | "
                         f"{100 * a[0]:.1f} → {100 * a[-1]:.1f} | {sc[0]:.0f} → {sc[-1]:.0f} | {sa[0]:.0f} → {sa[-1]:.0f} | {'✅' if ok else '❌'} |")
    (EXP / "H2_fusion" / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    t = np.arange(1, T + 1)
    for i, mode in enumerate(("same_sequence", "cross_sequence")):
        for j, (metric, label) in enumerate((("nll", "true-cell NLL"), ("ece", "top-1 ECE"), ("score", "mean score (expected-score D)"))):
            ax = axes[i, j]
            for r in rules:
                ax.plot(t, _mean_over_seeds(res, mode, r, metric), marker="o", ms=3, label=r)
            ax.set_title(f"{mode}: {label}")
            ax.set_xlabel("views t")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EXP / "H2_fusion" / "calibration_vs_views.png", dpi=120)


if __name__ == "__main__":
    main()
