"""Re-fit the belief's log-pooling parameters (α, β) on Mapillary view sequences (H2 follow-up).

    log P_t ∝ (α / t^β) · Σ_{i≤t} log p(g | v_i)

Phase 1 fit (α, β) on OSV-5M test episodes; PLAN.md asks for a re-fit on the views
agents actually see in E1 / E2. Two trajectory types, from the same starts as the
baseline study (5 per location):

- `look`: the 8 headings at the start node, in rotation order (E1 look-around).
- `walk`: the first T distinct views of the frontier explorer with 1 heading per node
  (the best non-privileged E2 policy in H0a): mostly forward-facing views along the road.

α is fit by golden-section search on mean true-cell NLL over every prefix t = 1..T for
each β on a grid, on the calibration half of the locations (same split as the baseline
study). Everything is reported on the evaluation half, per head seed:

- true-cell NLL and top-1 ECE / signed gap per t;
- **distance-space calibration**: the belief's self-assessed score E_{g~P}[S(argmax P, g)]
  vs the realised score of the argmax guess (what the confidence stop and the smooth
  Φ_true rely on).

The true cell is the cell centre nearest the start node (Mapillary has no admin
regions, and the Phase 1 admin assignment then picks cells up to 4,000 km away).

Post hoc (after the Phase 2 review, docs/Phase2_critique.md point 4): 95% cluster-bootstrap
CIs over locations for the key rules (episodes averaged over head seeds), and a sensitivity
re-fit that drops episodes whose nearest cell lies in another country than the location's.

Writes runs/phase2/fusion_fit.json (used by baseline_study.py) and
experiments/H2_fusion/results_mapillary.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

import numpy as np  # noqa: E402

from georl.decoders import cell_score_matrix  # noqa: E402
from georl.envs.mapillary_env import MapillaryWorld, location_centroid, make_e2  # noqa: E402
from georl.eval.metrics import cluster_bootstrap_ci  # noqa: E402
from georl.geo import haversine_km  # noqa: E402
from georl.perception.calibration import ece, golden_min, log_softmax  # noqa: E402
from georl.perception.multiview import pooled_log_probs  # noqa: E402
from georl.policies.explorers import FrontierExplorer  # noqa: E402
from georl.rewards.score import geoguessr_score  # noqa: E402

OUT = ROOT / "runs" / "phase2" / "fusion_fit.json"
REPORT = ROOT / "experiments" / "H2_fusion" / "results_mapillary.md"
BETA_GRID = np.round(np.arange(0, 1.0001, 0.1), 2)
PHASE1 = {"H2 sublinear 0.75 (same-seq calib)": (0.45, 0.75), "H2 best (same-seq calib)": (0.591, 0.95)}
CI_RULES = ("joint best β", "H2 sublinear 0.75 (same-seq calib)")  # adopted fit vs Phase 1 stopping values
TS = {"look": [0, 3, 7], "walk": [0, 7, 15, 23]}  # reported prefix lengths (0-based); walk end set from --walk-len
N_BOOT = 2000
HAND_MARKER = "<!-- hand-written below: kept by fit_fusion.py across re-runs -->"


class Sequences:
    """(E, T, C) float32 per-view log-probs + true cell index + truth lat/lon + location + start index."""

    def __init__(self, v, y, truth, loc, start):
        self.v, self.y, self.truth, self.loc, self.start = v, y, truth, loc, start

    def subset(self, m):
        return Sequences(self.v[m], self.y[m], self.truth[m], self.loc[m], self.start[m])

    def fused(self, alpha, beta, chunk=64):
        for s in range(0, len(self.v), chunk):
            yield s, pooled_log_probs(self.v[s : s + chunk], alpha, beta)

    def nll_sum(self, alpha, beta):
        tot = 0.0
        for s, f in self.fused(alpha, beta):
            y = self.y[s : s + len(f)]
            tot += -f[np.arange(len(f)), :, y].sum()
        return float(tot), self.v.shape[0] * self.v.shape[1]


def build(world, starts, kind, T):
    env = make_e2(world, 60)
    vs, ys, tr, locs, ks = [], [], [], [], []
    for loc, k, node, heading in starts:
        obs = env.reset_to(loc, start_node=node, heading_deg=heading)
        seq, seen = [], set()

        def take(o):
            if o.features["view_id"] not in seen:
                seen.add(o.features["view_id"])
                seq.append(o.features["cell_loglik"])

        take(obs)
        if kind == "look":
            for _ in range(7):
                obs = env.step(_rot()).obs
                take(obs)
        else:
            pol = FrontierExplorer(10_000, scan=1)
            while len(seq) < T and not obs.must_commit:
                pol._record(obs)
                a = pol.explore(obs)
                if a is None:
                    break
                obs = env.step(a).obs
                take(obs)
        if len(seq) < T:
            continue
        t = env.truth
        vs.append(np.stack(seq[:T]))
        tr.append((t.lat, t.lon))
        ys.append(int(np.argmin(haversine_km(t.lat, t.lon, world.cells[:, 0], world.cells[:, 1]))))
        locs.append(loc)
        ks.append(k)
    return Sequences(log_softmax(np.stack(vs).astype(np.float32)), np.array(ys), np.array(tr), np.array(locs),
                     np.array(ks))


def _rot():
    from georl.envs.base import Rotate

    return Rotate(45.0)


def fit(sets, beta):
    def f(la):
        tot = n = 0
        for s in sets:
            a, b = s.nll_sum(np.exp(la), beta)
            tot, n = tot + a, n + b
        return tot / n

    la = golden_min(f, np.log(0.02), np.log(5.0), tol=1e-2)
    return float(np.exp(la)), float(f(la))


def evaluate(s: Sequences, alpha, beta, S_true):
    """Per-t metrics on one sequence set. S_true: (E, C) true score of guessing each cell centre."""
    E, T, _ = s.v.shape
    nll, conf, corr, pred, real = (np.zeros((E, T)) for _ in range(5))
    for st, f in s.fused(alpha, beta):
        n = len(f)
        y = s.y[st : st + n]
        p = np.exp(f)
        g = p.argmax(-1)
        nll[st : st + n] = -f[np.arange(n), :, y]
        conf[st : st + n] = p.max(-1)
        corr[st : st + n] = g == y[:, None]
        real[st : st + n] = np.take_along_axis(S_true[st : st + n], g, axis=1)
        # self-assessed score of the argmax guess under P_t: sum_j P_t(j) S(guess, j)
        pred[st : st + n] = np.einsum("ntc,ntc->nt", p.astype(np.float32), SCORE[g])
    return {"nll": nll.mean(0), "ece": np.array([ece(conf[:, t], corr[:, t]) for t in range(T)]),
            "gap": conf.mean(0) - corr.mean(0), "pred": pred.mean(0), "real": real.mean(0),
            "score_ece": np.array([_score_ece(pred[:, t], real[:, t]) for t in range(T)]),
            # per-episode arrays for the CIs (not written to JSON)
            "ep": {"nll": nll, "gap": conf - corr, "pred": pred, "real": real}}


def _score_ece(pred, real, n_bins=10):
    """Mean |predicted − realised| score over equal-count bins of predicted score."""
    order = np.argsort(pred)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) * abs(pred[b].mean() - real[b].mean()) for b in bins if len(b)) / len(pred))


CELLS: np.ndarray = np.zeros((0, 2))
SCORE: np.ndarray = np.zeros((0, 0), dtype=np.float32)  # (C, C) cell-to-cell scores


def main() -> None:
    global CELLS, SCORE
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--starts", type=int, default=5)
    ap.add_argument("--walk-len", type=int, default=24, help="views per walk sequence")
    ap.add_argument("--split-seed", type=int, default=0)
    args = ap.parse_args()

    results = {"seeds": {}, "walk_len": args.walk_len}
    eps_store, sens = {}, {}
    for seed in args.seeds:
        world = MapillaryWorld(head_seed=seed)
        CELLS = world.cells
        if SCORE.shape[0] != len(CELLS):
            SCORE = cell_score_matrix(CELLS)
        locs = world.loc_ids
        perm = np.random.default_rng(args.split_seed).permutation(len(locs))
        calib = {locs[i] for i in perm[: len(locs) // 2]}
        probe = make_e2(world, 40)
        starts = []
        for loc in locs:  # identical starts to baseline_study.py
            for k in range(args.starts):
                o = probe.reset_to(loc, seed=int(loc) * 1000 + k)
                starts.append((loc, k, o.node_id, o.heading_deg))
        sets = {"look": build(world, starts, "look", 8), "walk": build(world, starts, "walk", args.walk_len)}
        cal = {k: s.subset(np.isin(s.loc, list(calib))) for k, s in sets.items()}
        ev = {k: s.subset(~np.isin(s.loc, list(calib))) for k, s in sets.items()}
        print(f"seed {seed}: look {len(sets['look'].v)} seqs, walk {len(sets['walk'].v)} seqs "
              f"({len(starts) - len(sets['walk'].v)} walks too short)", flush=True)

        fits = {}
        for name, which in (("look", ["look"]), ("walk", ["walk"]), ("joint", ["look", "walk"])):
            grid = {b: fit([cal[w] for w in which], b) for b in BETA_GRID}
            b_best = min(grid, key=lambda b: grid[b][1])
            fits[f"{name} best β"] = (grid[b_best][0], float(b_best))
            fits[f"{name} β=0.7"] = (grid[0.7][0], 0.7)
            print(f"  {name}: best β={b_best} α={grid[b_best][0]:.3f} nll={grid[b_best][1]:.3f}", flush=True)
        for k, v in PHASE1.items():
            fits[k] = v

        # sensitivity: drop episodes whose nearest cell (the proxy truth) is in another country
        cc = np.array([key.split("|")[0] for key in world.cell_keys])
        same = {k: cc[s.y] == np.array([world.locations[l].country for l in s.loc]) for k, s in cal.items()}
        grid = {b: fit([cal[w].subset(same[w]) for w in ("look", "walk")], b) for b in BETA_GRID}
        b_best = min(grid, key=lambda b: grid[b][1])
        sens[seed] = {"alpha": grid[b_best][0], "beta": float(b_best),
                      "dropped_calib_episodes": {k: int((~m).sum()) for k, m in same.items()},
                      "calib_episodes": {k: int(len(m)) for k, m in same.items()}}
        print(f"  joint, same-country truth cells only: best β={b_best} α={grid[b_best][0]:.3f}", flush=True)

        out = {}
        for name, (a, b) in fits.items():
            out[name] = {"alpha": a, "beta": b}
            for kind, s in ev.items():
                S_true = geoguessr_score(haversine_km(s.truth[:, None, 0], s.truth[:, None, 1],
                                                      CELLS[None, :, 0], CELLS[None, :, 1]))
                r = evaluate(s, a, b, S_true)
                if name in CI_RULES:
                    eps_store.setdefault((name, kind), []).append((s.loc, s.start, r["ep"]))
                out[name][kind] = {k: v.tolist() for k, v in r.items() if k != "ep"}
        results["seeds"][seed] = out
    results["ci"] = confidence_intervals(eps_store, args.walk_len)
    results["nearest_cell"] = {"refit_same_country": sens, **proxy_stats(world)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    report(results)


def _ts(kind, walk_len):
    return TS["look"] if kind == "look" else [0, 7, 15, walk_len - 1]


def confidence_intervals(store, walk_len):
    """Per (rule, kind, metric, t): mean and 95% cluster-bootstrap CI over locations.

    Episodes are matched across head seeds by (location, start) and averaged over seeds first (as in H0a).
    score-ECE is not an episode mean: it is recomputed on each location resample, over all seeds' episodes pooled.
    """
    out = {}
    for (name, kind), runs in store.items():
        keys = [set(zip(l, k)) for l, k, _ in runs]
        common = sorted(set.intersection(*keys))
        idx = [{key: i for i, key in enumerate(zip(l, k))} for l, k, _ in runs]
        locs = np.array([c[0] for c in common])
        res = {}
        for t in _ts(kind, walk_len):
            def avg(metric, t=t):
                return np.mean([ep[metric][[ix[c] for c in common], t] for (_, _, ep), ix in zip(runs, idx)], axis=0)

            nll, gap, pred, real = avg("nll"), avg("gap"), avg("pred"), avg("real")
            # score-ECE: pool every seed's episodes, resample locations
            P = np.concatenate([ep["pred"][[ix[c] for c in common], t] for (_, _, ep), ix in zip(runs, idx)])
            R = np.concatenate([ep["real"][[ix[c] for c in common], t] for (_, _, ep), ix in zip(runs, idx)])
            L_all = np.tile(locs, len(runs))
            uniq = np.unique(locs)
            rows_of = {u: np.flatnonzero(L_all == u) for u in uniq}
            rng = np.random.default_rng(0)
            boots = [_score_ece(P[ix], R[ix]) for ix in
                     (np.concatenate([rows_of[u] for u in rng.choice(uniq, len(uniq))]) for _ in range(N_BOOT))]
            res[t + 1] = {"nll": cluster_bootstrap_ci(nll, locs, N_BOOT), "gap": cluster_bootstrap_ci(gap, locs, N_BOOT),
                          "pred_minus_real": cluster_bootstrap_ci(pred - real, locs, N_BOOT),
                          "score_ece": (_score_ece(P, R), *np.quantile(boots, [0.025, 0.975]).tolist())}
        out.setdefault(name, {})[kind] = {"n_locations": int(len(np.unique(locs))), "n_episodes": len(common), "t": res}
    return out


def proxy_stats(world):
    """How far the nearest-cell proxy truth is from the location, and how often it is in another country."""
    cc = np.array([key.split("|")[0] for key in world.cell_keys])
    km, other = [], []
    for loc_id in world.loc_ids:
        lat, lon = location_centroid(world.locations[loc_id])
        d = haversine_km(lat, lon, world.cells[:, 0], world.cells[:, 1])
        i = int(np.argmin(d))
        km.append(float(d[i]))
        other.append(cc[i] != world.locations[loc_id].country)
    km = np.array(km)
    return {"centroid_to_nearest_cell_km": {"median": float(np.median(km)), "p90": float(np.quantile(km, 0.9)),
                                            "max": float(km.max())},
            "locations_nearest_cell_other_country": int(np.sum(other)), "locations": len(km)}


def report(results):
    seeds = list(results["seeds"])
    names = list(results["seeds"][seeds[0]])

    def m(name, kind, key, t):
        return np.mean([results["seeds"][s][name][kind][key][t] for s in seeds])

    def par(name, key):
        return np.mean([results["seeds"][s][name][key] for s in seeds])

    T = results["walk_len"]
    L = ["# H2 follow-up: (α, β) re-fit on Mapillary view sequences (written by `scripts/phase2/fit_fusion.py`)", "",
         f"Head seeds {seeds}; calibration / evaluation halves of the 296 locations as in H0a; 5 starts each. "
         f"`look` = the 8 start headings (E1); `walk` = the first {T} views of the 1-heading frontier explorer (E2). "
         "Metrics on the evaluation half, mean over seeds. True cell = nearest cell centre.", "",
         "Score calibration: `pred` is the belief's self-assessed E[S] of its argmax guess, `real` the realised score; "
         "score-ECE is the mean |pred − real| over 10 equal-count bins.", ""]
    for kind, ts in (("look", [0, 3, 7]), ("walk", [0, 7, 15, T - 1])):
        L += [f"## {kind}", "",
              "| Rule | α | β | " + " | ".join(f"NLL t={t + 1}" for t in ts) + " | " + " | ".join(f"gap t={t + 1}" for t in ts)
              + " | " + " | ".join(f"pred/real t={t + 1}" for t in ts) + " | " + " | ".join(f"score-ECE t={t + 1}" for t in ts) + " |",
              "|---|---|---|" + "---|" * (4 * len(ts))]
        for n in names:
            L.append(f"| {n} | {par(n, 'alpha'):.3f} | {par(n, 'beta'):.2f} | "
                     + " | ".join(f"{m(n, kind, 'nll', t):.2f}" for t in ts) + " | "
                     + " | ".join(f"{m(n, kind, 'gap', t):+.3f}" for t in ts) + " | "
                     + " | ".join(f"{m(n, kind, 'pred', t):.0f}/{m(n, kind, 'real', t):.0f}" for t in ts) + " | "
                     + " | ".join(f"{m(n, kind, 'score_ece', t):.0f}" for t in ts) + " |")
        L.append("")
    L += _report_post_hoc(results)
    # keep the hand-written interpretation below the marker across re-runs
    if REPORT.exists() and HAND_MARKER in (old := REPORT.read_text(encoding="utf-8")):
        L += ["", HAND_MARKER + old.split(HAND_MARKER, 1)[1].rstrip("\n")]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


def _report_post_hoc(results) -> list[str]:
    L = []
    if "ci" in results:
        L += ["## 95% CIs for the adopted fit and the Phase 1 values (post hoc)", "",
              "Cluster bootstrap over evaluation locations (2000 resamples). NLL, signed top-1 gap and pred − real are "
              "per-episode values averaged over head seeds. score-ECE pools every seed's episodes and is recomputed on "
              "each location resample, so its point value differs slightly from the seed-mean tables above.", ""]
        for kind in ("look", "walk"):
            for name, by_kind in results["ci"].items():
                c = by_kind[kind]
                ts = list(c["t"])
                L += [f"**{kind}, {name}** ({c['n_locations']} locations, {c['n_episodes']} episodes)", "",
                      "| Metric | " + " | ".join(f"t={t}" for t in ts) + " |", "|---|" + "---|" * len(ts)]
                for key, lab, f in (("nll", "NLL", "{:.2f} [{:.2f}, {:.2f}]"), ("gap", "Signed top-1 gap", "{:+.3f} [{:+.3f}, {:+.3f}]"),
                                    ("pred_minus_real", "Self-assessed − realised score", "{:+.0f} [{:+.0f}, {:+.0f}]"),
                                    ("score_ece", "score-ECE", "{:.0f} [{:.0f}, {:.0f}]")):
                    L.append(f"| {lab} | " + " | ".join(f.format(*c["t"][t][key]) for t in ts) + " |")
                L.append("")
    if "nearest_cell" in results:
        n = results["nearest_cell"]
        d = n["centroid_to_nearest_cell_km"]
        L += ["## Caveat: the true cell is a proxy (post hoc)", "",
              f"The true cell is the cell centre nearest the start node. From a location's centroid, the nearest centre is a "
              f"median {d['median']:.1f} km away (p90 {d['p90']:.0f} km, max {d['max']:.0f} km), and for "
              f"{n['locations_nearest_cell_other_country']} of {n['locations']} locations it lies in another country "
              "(small countries, borders, and the 4 countries with no cell). Sensitivity re-fit (joint, calibration "
              "half) without the episodes whose nearest cell is in another country:", "",
              "| Head seed | α | β | Calibration episodes dropped (look / walk) |", "|---|---|---|---|"]
        for seed, r in n["refit_same_country"].items():
            dr, tot = r["dropped_calib_episodes"], r["calib_episodes"]
            L.append(f"| {seed} | {r['alpha']:.3f} | {r['beta']:.2f} | {dr['look']}/{tot['look']} / {dr['walk']}/{tot['walk']} |")
        full = [results["seeds"][s]["joint best β"] for s in results["seeds"]]
        betas = ", ".join(sorted({"%.2f" % f["beta"] for f in full}))
        alphas = [f["alpha"] for f in full]
        L += ["", f"Full joint fit, same seeds: α {min(alphas):.3f}–{max(alphas):.3f}, β {betas}.", ""]
    return L


if __name__ == "__main__":
    main()
