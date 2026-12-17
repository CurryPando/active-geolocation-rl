"""Phase 2 baseline study and H0a (perceptual headroom), see experiments/H0a_headroom/README.md.

Runs every baseline on identical starts (5 per location by default) for each Phase 1
head seed, tunes step budgets / thresholds on the calibration half of the locations,
and reports the evaluation half with cluster-bootstrap CIs over locations.

    uv run python scripts/phase2/baseline_study.py
    uv run python scripts/phase2/baseline_study.py --analyse-only   # re-write results.md from the CSV

Outputs: runs/phase2/baselines/episodes.csv, ceilings.csv;
experiments/H0a_headroom/results.md.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from georl.envs.mapillary_env import DonorPanoGraphEnv, MapillaryWorld, make_e1, make_e2  # noqa: E402
from georl.envs.wrappers import ForcedCommitWrapper  # noqa: E402
from georl.eval.metrics import cluster_bootstrap_ci  # noqa: E402
from georl.geo import haversine_km  # noqa: E402
from georl.perception.provider import BeliefGuessProvider  # noqa: E402
from georl.policies.baselines import LookAround, NeverMove, RandomWalk  # noqa: E402
from georl.policies.explorers import ConfidenceStop, FrontierExplorer, OracleExplorer  # noqa: E402
from georl.rewards.score import geoguessr_score  # noqa: E402

OUT = ROOT / "runs" / "phase2" / "baselines"
EXP = ROOT / "experiments" / "H0a_headroom"
RESULTS = EXP / "results.md"
KS = (8, 16, 24, 32, 39)
SCANS = (1, 3, 8)
TAUS = (1500, 2000, 2500, 3000, 3250, 3500, 3750, 4000, 4250, 4500)
FUSION_FIT = ROOT / "runs" / "phase2" / "fusion_fit.json"
FIT_RULE = "joint best β"
PHASE1_ALPHA_BETA = (0.45, 0.75)  # H2 sublinear 0.75, same-sequence calibration (OSV-5M)


def fusion_params(source: str) -> tuple[float, float]:
    """(α, β) for the confidence stop and the oracle's smooth tie-break.

    "mapillary": the seed-mean of fit_fusion.py's joint fit; "phase1": the H2 values.
    """
    if source == "phase1":
        return PHASE1_ALPHA_BETA
    import json

    if not FUSION_FIT.exists():
        sys.exit(f"{FUSION_FIT} missing; run fit_fusion.py or pass --fusion phase1")
    fits = json.loads(FUSION_FIT.read_text(encoding="utf-8"))["seeds"].values()
    return (float(np.mean([f[FIT_RULE]["alpha"] for f in fits])), float(np.mean([f[FIT_RULE]["beta"] for f in fits])))


ALPHA, BETA = PHASE1_ALPHA_BETA  # set in main() from --fusion


def policies(world, budget):
    """name -> (env, policy factory, family). Factories take the env (oracle needs it)."""
    e1, e2 = make_e1(world, budget), make_e2(world, budget)
    out = {
        "never_move": (e2, lambda e: NeverMove(), "never_move"),
        "look_around": (e1, lambda e: LookAround(8), "look_around"),
        "oracle_e1": (e1, lambda e: OracleExplorer(e, ALPHA, BETA), "oracle_e1"),
        "oracle_e2": (e2, lambda e: OracleExplorer(e, ALPHA, BETA), "oracle_e2"),
        # post-hoc null control: same oracle, views from a different location
        "oracle_e1_null": (DonorPanoGraphEnv(world, budget, allow_move=False), lambda e: OracleExplorer(e, ALPHA, BETA), "null"),
        "oracle_e2_null": (DonorPanoGraphEnv(world, budget, allow_move=True), lambda e: OracleExplorer(e, ALPHA, BETA), "null"),
        "look_around_null": (DonorPanoGraphEnv(world, budget, allow_move=False), lambda e: LookAround(8), "null"),
    }
    for k in KS:
        out[f"random_k{k}"] = (e2, lambda e, k=k: RandomWalk(k), "random")
        for s in SCANS:
            out[f"frontier_s{s}_k{k}"] = (e2, lambda e, k=k, s=s: FrontierExplorer(k, scan=s), "frontier")
    for s in (1, 8):
        for tau in TAUS:
            out[f"confstop_s{s}_t{tau}"] = (
                e2, lambda e, s=s, tau=tau: ConfidenceStop(FrontierExplorer(budget - 1, scan=s), tau, world.cells, ALPHA, BETA),
                "confstop")
    return out


def run_one(env, policy, loc, node, heading):
    prov = BeliefGuessProvider(env.cells, decoder="argmax")
    wrapped = ForcedCommitWrapper(env, prov)
    prov.reset()
    policy.reset(0)
    obs = env.reset_to(loc, start_node=node, heading_deg=heading)
    wrapped._last_obs = obs
    prov.observe(obs)
    moves = 0
    while True:
        a = policy.act(obs, prov)
        moves += type(a).__name__ == "Move"
        r = wrapped.step(a)
        if r.done:
            i = r.info
            return {"score": i["score"], "raw_score": i["raw_score"], "distance_km": i["distance_km"],
                    "steps": i["steps"], "moves": moves, "forced": i["forced_reason"] or ""}
        obs = r.obs
        prov.observe(obs)


def ceilings(world, loc_id, node, scores_fn):
    """PRIVILEGED headroom ceilings for one start (argmax-decoded true score)."""
    loc = world.locations[loc_id]
    lp_start = np.stack([world.view_logp(v) for v in _vids(loc, node)]).astype(float)
    all_lp = np.stack([world.view_logp(v) for n in loc.graph.nodes for v in _vids(loc, n)]).astype(float)
    s = scores_fn
    return {"ceil_start_all8": float(s[np.argmax(lp_start.sum(0))]),
            "ceil_best_single_view": float(s[np.argmax(all_lp, axis=1)].max()),
            "ceil_all_views": float(s[np.argmax(all_lp.sum(0))])}


def _vids(loc, node):
    from georl.envs.pano_render import view_id

    return [view_id(node, h, 1.0) for h in loc.headings]


def run(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ceil_rows = [], []
    for seed in args.seeds:
        world = MapillaryWorld(head_seed=seed)
        locs = world.loc_ids
        perm = np.random.default_rng(args.split_seed).permutation(len(locs))
        calib = {locs[i] for i in perm[: len(locs) // 2]}
        probe = make_e2(world, args.budget)
        starts = []
        for loc in locs:
            for k in range(args.starts):
                o = probe.reset_to(loc, seed=int(loc) * 1000 + k)
                starts.append((loc, k, o.node_id, o.heading_deg))
        pols = policies(world, args.budget)
        t0 = time.time()
        for loc, k, node, heading in starts:
            truth = world.locations[loc].graph.nodes[node]
            sc = geoguessr_score(haversine_km(truth.lat, truth.lon, world.cells[:, 0], world.cells[:, 1]))
            base = {"head_seed": seed, "loc": loc, "start": k, "split": "calib" if loc in calib else "eval",
                    "junction": world.locations[loc].has_junction, "country": world.locations[loc].country}
            ceil_rows.append({**base, **ceilings(world, loc, node, sc)})
            for name, (env, make, fam) in pols.items():
                rows.append({**base, "policy": name, "family": fam, **run_one(env, make(env), loc, node, heading)})
        print(f"head seed {seed}: {len(starts)} starts x {len(pols)} policies in {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "episodes.csv", index=False)
    pd.DataFrame(ceil_rows).to_csv(OUT / "ceilings.csv", index=False)


# ------------------------------------------------------------------ analysis
def _per_episode(df, policy):
    """Score per (loc, start), averaged over head seeds."""
    d = df[df.policy == policy].groupby(["loc", "start"], as_index=False).agg(
        score=("score", "mean"), raw=("raw_score", "mean"), steps=("steps", "mean"), moves=("moves", "mean"),
        km=("distance_km", "median"), junction=("junction", "first"))
    return d.sort_values(["loc", "start"]).reset_index(drop=True)


def _ci(values, clusters):
    m, lo, hi = cluster_bootstrap_ci(values, clusters, n_boot=2000)
    return f"{m:.0f} [{lo:.0f}, {hi:.0f}]"


def _seed_range(df, policy):
    ms = df[df.policy == policy].groupby("head_seed").score.mean()
    return f"{ms.min():.0f}–{ms.max():.0f}"


def analyse(args) -> None:
    eps = pd.read_csv(OUT / "episodes.csv", dtype={"loc": str})
    ceil = pd.read_csv(OUT / "ceilings.csv", dtype={"loc": str})
    cal, ev = eps[eps.split == "calib"], eps[eps.split == "eval"]
    cal_means = cal.groupby("policy").score.mean()
    fam = eps.groupby("policy").family.first()

    def best(family):
        names = fam[fam == family].index
        return cal_means[names].idxmax()

    tuned = {"random walk": best("random"), "frontier": best("frontier"), "confidence stop": best("confstop")}
    main = [("Never move (E2)", "never_move"), ("Look around 8 (E1)", "look_around"),
            (f"Random walk, tuned ({tuned['random walk']})", tuned["random walk"]),
            (f"Frontier, tuned ({tuned['frontier']})", tuned["frontier"]),
            (f"Confidence stop, tuned ({tuned['confidence stop']})", tuned["confidence stop"]),
            ("Oracle E1 (privileged)", "oracle_e1"), ("Oracle E2 (privileged)", "oracle_e2")]

    n_loc = ev["loc"].nunique()
    n_ep = len(_per_episode(ev, "never_move"))
    L = ["# H0a results (written by `scripts/phase2/baseline_study.py`)", "",
         f"Evaluation half: {n_loc} locations × {args.starts} starts = {n_ep} episodes; budget {args.budget}; "
         f"head seeds {sorted(eps.head_seed.unique().tolist())}. Calibration half ({cal['loc'].nunique()} locations) tunes k / scan / τ.",
         "Scores are per-episode means over head seeds; CIs are 95% cluster bootstraps over locations (2000 resamples). "
         "Forced-commit score is the headline; raw (benchmark-rules) is the same unless a policy timed out.",
         f"Confidence stop and oracle tie-break use α = {ALPHA:.3f}, β = {BETA:.2f} (`--fusion {args.fusion}`).", "",
         "## Policies (evaluation half)", "",
         "| Policy | Score | Single-road | Junction | Raw | Median km | Steps | Moves | Seed range |",
         "|---|---|---|---|---|---|---|---|---|"]
    for label, p in main:
        d = _per_episode(ev, p)
        sr, jn = d[~d.junction], d[d.junction]
        L.append(f"| {label} | {_ci(d.score, d['loc'])} | {_ci(sr.score, sr['loc'])} | {_ci(jn.score, jn['loc'])} | "
                 f"{d.raw.mean():.0f} | {d.km.median():.0f} | {d.steps.mean():.1f} | {d.moves.mean():.1f} | {_seed_range(ev, p)} |")

    ce = ceil[ceil.split == "eval"].groupby(["loc", "start"], as_index=False).agg(
        a=("ceil_start_all8", "mean"), b=("ceil_best_single_view", "mean"), c=("ceil_all_views", "mean"),
        junction=("junction", "first"))
    L += ["", "## Headroom ceilings (privileged, no step budget, evaluation half)", "",
          "| Ceiling | Score | Single-road | Junction |", "|---|---|---|---|"]
    for label, col in [("All 8 views at the start node", "a"), ("Best single view anywhere in the graph", "b"),
                       ("All views in the graph pooled", "c")]:
        sr, jn = ce[~ce.junction], ce[ce.junction]
        L.append(f"| {label} | {_ci(ce[col], ce['loc'])} | {_ci(sr[col], sr['loc'])} | {_ci(jn[col], jn['loc'])} |")

    def diff(a, b, mask=None):
        da, db = _per_episode(ev, a), _per_episode(ev, b)
        x = da.score.values - db.score.values
        cl = da["loc"].values
        if mask is not None:
            m = da.junction.values == mask
            x, cl = x[m], cl[m]
        return cluster_bootstrap_ci(x, cl, n_boot=2000)

    L += ["", "## Paired differences (evaluation half)", "",
          "| Contrast | All | Single-road | Junction |", "|---|---|---|---|"]
    contrasts = [("**Movement headroom: oracle E2 − oracle E1**", "oracle_e2", "oracle_e1"),
                 ("Null control (post hoc): oracle E2 − oracle E1 on donor views", "oracle_e2_null", "oracle_e1_null"),
                 ("Look-around headroom: oracle E1 − look around", "oracle_e1", "look_around"),
                 ("Null control (post hoc): oracle E1 − look around on donor views", "oracle_e1_null", "look_around_null"),
                 ("Look around − never move", "look_around", "never_move"),
                 ("Tuned frontier − look around", tuned["frontier"], "look_around"),
                 ("Tuned confidence stop − look around", tuned["confidence stop"], "look_around"),
                 ("Tuned random walk − look around", tuned["random walk"], "look_around")]
    res = {}
    for label, a, b in contrasts:
        cells = [diff(a, b, m) for m in (None, False, True)]
        res[label] = cells
        L.append(f"| {label} | " + " | ".join(f"{m:+.0f} [{lo:+.0f}, {hi:+.0f}]" for m, lo, hi in cells) + " |")

    # score vs steps for the frontier family (Pareto data)
    L += ["", "## Score vs. steps, frontier explorer (evaluation half)", "",
          "| k | " + " | ".join(f"scan {s}" for s in SCANS) + " |", "|---|" + "---|" * len(SCANS)]
    for k in KS:
        L.append(f"| {k} | " + " | ".join(
            f"{_per_episode(ev, f'frontier_s{s}_k{k}').score.mean():.0f} ({_per_episode(ev, f'frontier_s{s}_k{k}').steps.mean():.0f} st)"
            for s in SCANS) + " |")
    L += ["", "| τ | " + " | ".join(f"conf. stop scan {s}" for s in (1, 8)) + " |", "|---|---|---|"]
    for tau in TAUS:
        L.append(f"| {tau} | " + " | ".join(
            f"{_per_episode(ev, f'confstop_s{s}_t{tau}').score.mean():.0f} ({_per_episode(ev, f'confstop_s{s}_t{tau}').steps.mean():.1f} st)"
            for s in (1, 8)) + " |")

    # verdict per the pre-registered kill criterion
    m, lo, hi = res["**Movement headroom: oracle E2 − oracle E1**"][0]
    fm, flo, fhi = res["Tuned frontier − look around"][0]
    cm, clo, chi = res["Tuned confidence stop − look around"][0]
    explorer_beats = flo > 0 or clo > 0
    if hi < 100:
        verdict = "dead"
    elif lo > 200 and explorer_beats:
        verdict = "promising"
    else:
        verdict = "inconclusive"
    L += ["", "## Verdict (pre-registered criterion)", "",
          f"Movement headroom {m:+.0f} [{lo:+.0f}, {hi:+.0f}]; non-privileged explorer beats look-around: "
          f"{'yes' if explorer_beats else 'no'} (frontier {fm:+.0f} [{flo:+.0f}, {fhi:+.0f}], confidence stop {cm:+.0f} [{clo:+.0f}, {chi:+.0f}]).",
          f"**Verdict: {verdict}.**"]
    EXP.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


def main() -> None:
    global ALPHA, BETA, OUT, RESULTS
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--starts", type=int, default=5)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--fusion", choices=("mapillary", "phase1"), default="mapillary",
                    help="(α, β) source for the confidence stop and oracle tie-break")
    ap.add_argument("--tag", default="", help="suffix for the output CSVs and results file")
    args = ap.parse_args()
    ALPHA, BETA = fusion_params(args.fusion)
    OUT = OUT / args.tag if args.tag else OUT
    RESULTS = EXP / (f"results_{args.tag}.md" if args.tag else "results.md")
    print(f"fusion ({args.fusion}): alpha={ALPHA:.3f} beta={BETA:.2f}")
    if not args.analyse_only:
        run(args)
    analyse(args)


if __name__ == "__main__":
    main()
