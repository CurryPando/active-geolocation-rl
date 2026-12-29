"""Phase 2 baseline study and H0a (perceptual headroom), see experiments/H0a_headroom/README.md.

Runs every baseline on identical starts (5 per location by default) for each Phase 1
head seed, tunes step budgets / thresholds on the calibration half of the locations,
and reports the evaluation half with cluster-bootstrap CIs over locations.

    uv run python scripts/phase2/baseline_study.py
    uv run python scripts/phase2/baseline_study.py --analyse-only   # re-write results.md from the CSV
    uv run python scripts/phase2/baseline_study.py --fusion phase1 --policies '*snull' 'frontier_side*' --merge
        # run only some policies and merge them into the existing episodes.csv (ceilings are recomputed)

Outputs: runs/phase2/baselines/episodes.csv, ceilings.csv;
experiments/H0a_headroom/results.md.
"""

from __future__ import annotations

import argparse
import fnmatch
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from georl.envs.mapillary_env import (  # noqa: E402
    BandDonorPanoGraphEnv,
    DonorPanoGraphEnv,
    MapillaryWorld,
    PanoGraphEnv,
    SurrogateTruthPanoGraphEnv,
    location_centroid,
    make_e1,
    make_e2,
    road_angle_deg,
)
from georl.envs.wrappers import ForcedCommitWrapper  # noqa: E402
from georl.eval.metrics import cluster_bootstrap_ci  # noqa: E402
from georl.geo import haversine_km  # noqa: E402
from georl.perception.provider import BeliefGuessProvider  # noqa: E402
from georl.policies.baselines import LookAround, NeverMove, RandomWalk  # noqa: E402
from georl.policies.explorers import ConfidenceStop, FrontierExplorer, OracleExplorer  # noqa: E402
from georl.rewards.score import geoguessr_score  # noqa: E402
from georl.splits import calib_eval, original_locations  # noqa: E402

OUT = ROOT / "runs" / "phase2" / "baselines"
EXP = ROOT / "experiments" / "H0a_headroom"
RESULTS = EXP / "results.md"
KS = (8, 16, 24, 32, 39)
SCANS = (1, 3, 8)
TAUS = (1500, 2000, 2500, 3000, 3250, 3500, 3750, 4000, 4250, 4500)
SHORT_KS = (2, 3, 4, 5, 6)  # H5 follow-up: budgets the original grid left out
MIN_STEPS = (2, 3, 4)  # H5 follow-up: confidence stop that first walks this many steps
FUSION_FIT = ROOT / "runs" / "phase2" / "fusion_fit.json"
FIT_RULE = "joint best β"
PHASE1_ALPHA_BETA = (0.45, 0.75)  # H2 sublinear 0.75, same-sequence calibration (OSV-5M)
BAND_KM = (300.0, 1500.0)  # band-matched donor null (post hoc, after the Phase 2 review)
LOG_VIEWS = {"frontier_s1_k39"}  # policies whose view sequence is logged (H0b budget-matched clues)
DONOR_BANDS = (0, 1500, 3000, 6000, 25000)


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


def policies(world, budget, radii_km=None):
    """name -> (env, policy factory, family). Factories take the env (oracle needs it).

    `radii_km` (real look-around errors on the calibration half) enables the surrogate-truth null.
    """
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
    # post-hoc nulls in the real score regime (after the Phase 2 review, docs/reviews/Phase2_critique.md point 1)
    b1, b2 = (BandDonorPanoGraphEnv(world, budget, allow_move=m, min_km=BAND_KM[0], max_km=BAND_KM[1]) for m in (False, True))
    out |= {"oracle_e1_bnull": (b1, lambda e: OracleExplorer(e, ALPHA, BETA), "null"),
            "oracle_e2_bnull": (b2, lambda e: OracleExplorer(e, ALPHA, BETA), "null"),
            "look_around_bnull": (b1, lambda e: LookAround(8), "null")}
    if radii_km is not None:
        s1, s2 = (SurrogateTruthPanoGraphEnv(world, budget, allow_move=m, radii_km=radii_km) for m in (False, True))
        out |= {"oracle_e1_snull": (s1, lambda e: OracleExplorer(e, ALPHA, BETA), "null"),
                "oracle_e2_snull": (s2, lambda e: OracleExplorer(e, ALPHA, BETA), "null"),
                "look_around_snull": (s1, lambda e: LookAround(8), "null")}
    # heading ablation (point 2): same frontier explorer, camera turned after every move. Not tuned on.
    side = PanoGraphEnv(world, budget, allow_move=True, arrive_offset_deg=90.0)
    back = PanoGraphEnv(world, budget, allow_move=True, arrive_offset_deg=180.0)
    for k in KS:
        out[f"frontier_side_s1_k{k}"] = (side, lambda e, k=k: FrontierExplorer(k, scan=1), "ablation")
    out["frontier_back_s1_k39"] = (back, lambda e: FrontierExplorer(39, scan=1), "ablation")
    for k in KS:
        out[f"random_k{k}"] = (e2, lambda e, k=k: RandomWalk(k), "random")
        for s in SCANS:
            out[f"frontier_s{s}_k{k}"] = (e2, lambda e, k=k, s=s: FrontierExplorer(k, scan=s), "frontier")
    for s in (1, 8):
        for tau in TAUS:
            out[f"confstop_s{s}_t{tau}"] = (
                e2, lambda e, s=s, tau=tau: ConfidenceStop(FrontierExplorer(budget - 1, scan=s), tau, world.cells, ALPHA, BETA),
                "confstop")
    # H5 follow-up baselines: not part of the Phase 2 tuning families (run them with --short)
    for k in SHORT_KS:
        out[f"frontier_s1_k{k}"] = (e2, lambda e, k=k: FrontierExplorer(k, scan=1), "short")
    for m in MIN_STEPS:
        for tau in TAUS:
            out[f"confstop_s1_m{m}_t{tau}"] = (
                e2, lambda e, m=m, tau=tau: ConfidenceStop(FrontierExplorer(budget - 1, scan=1), tau, world.cells, ALPHA, BETA,
                                                           min_steps=m), "short")
    return out


def run_one(env, policy, loc, node, heading, log_views=False):
    prov = BeliefGuessProvider(env.cells, decoder="argmax")
    wrapped = ForcedCommitWrapper(env, prov)
    prov.reset()
    policy.reset(0)
    obs = env.reset_to(loc, start_node=node, heading_deg=heading)
    wrapped._last_obs = obs
    prov.observe(obs)
    moves, views = 0, [obs.features["view_id"]]
    while True:
        a = policy.act(obs, prov)
        moves += type(a).__name__ == "Move"
        r = wrapped.step(a)
        if r.done:
            i = r.info
            out = {"score": i["score"], "raw_score": i["raw_score"], "distance_km": i["distance_km"],
                   "steps": i["steps"], "moves": moves, "forced": i["forced_reason"] or ""}
            if log_views:
                out["views"] = ";".join(views)
            return out
        obs = r.obs
        views.append(obs.features["view_id"])
        prov.observe(obs)


def ceilings(world, loc_id, node, scores_fn):
    """PRIVILEGED headroom ceilings for one start (argmax-decoded true score)."""
    loc = world.locations[loc_id]
    lp_start = np.stack([world.view_logp(v) for v in _vids(loc, node)]).astype(float)
    pairs = [(n, h) for n in loc.graph.nodes for h in loc.headings]
    all_lp = np.stack([world.view_logp(v) for n in loc.graph.nodes for v in _vids(loc, n)]).astype(float)
    # heading relative to the nearest road axis (graph edge bearings), snapped to 0 / 45 / 90
    ang = np.array([np.nan if (a := road_angle_deg(loc, n, h)) is None else 45.0 * round(a / 45.0) for n, h in pairs])
    s = scores_fn

    def pooled(mask):
        return float(s[np.argmax(all_lp[mask].sum(0))]) if mask.any() else float("nan")

    return {"ceil_start_all8": float(s[np.argmax(lp_start.sum(0))]),
            "ceil_best_single_view": float(s[np.argmax(all_lp, axis=1)].max()),
            "ceil_all_views": float(s[np.argmax(all_lp.sum(0))]),
            "ceil_axis_views": pooled(ang == 0.0), "ceil_side_views": pooled(ang == 90.0)}


def _vids(loc, node):
    from georl.envs.pano_render import view_id

    return [view_id(node, h, 1.0) for h in loc.headings]


def run(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ceil_rows = [], []
    for seed in args.seeds:
        world = MapillaryWorld(head_seed=seed, locations=original_locations())
        locs = world.loc_ids
        calib = set(calib_eval()[0])
        probe = make_e2(world, args.budget)
        starts = []
        for loc in locs:
            for k in range(args.starts):
                o = probe.reset_to(loc, seed=int(loc) * 1000 + k)
                starts.append((loc, k, o.node_id, o.heading_deg))
        # surrogate-truth null radii: this head's real look-around errors on the calibration half
        e1 = make_e1(world, args.budget)
        radii = [run_one(e1, LookAround(8), loc, node, heading)["distance_km"]
                 for loc, k, node, heading in starts if loc in calib]
        pols = policies(world, args.budget, radii_km=radii)
        pols = {n: v for n, v in pols.items() if (v[2] == "short") == args.short}
        if args.policies:
            pols = {n: v for n, v in pols.items() if any(fnmatch.fnmatch(n, pat) for pat in args.policies)}
            if not pols:
                sys.exit(f"no policy matches {args.policies}")
        print(f"head seed {seed}: {len(pols)} policies: {', '.join(pols)}", flush=True)
        t0 = time.time()
        for loc, k, node, heading in starts:
            truth = world.locations[loc].graph.nodes[node]
            sc = geoguessr_score(haversine_km(truth.lat, truth.lon, world.cells[:, 0], world.cells[:, 1]))
            base = {"head_seed": seed, "loc": loc, "start": k, "split": "calib" if loc in calib else "eval",
                    "junction": world.locations[loc].has_junction, "country": world.locations[loc].country}
            if not args.short:
                ceil_rows.append({**base, **ceilings(world, loc, node, sc)})
            for name, (env, make, fam) in pols.items():
                if hasattr(env, "covers") and not env.covers(loc):
                    continue  # band-donor null: no donor in the band for this location
                rows.append({**base, "policy": name, "family": fam,
                             **run_one(env, make(env), loc, node, heading, log_views=name in LOG_VIEWS)})
        print(f"head seed {seed}: {len(starts)} starts x {len(pols)} policies in {time.time() - t0:.0f}s", flush=True)
    new, ceil_new = pd.DataFrame(rows), pd.DataFrame(ceil_rows)
    if args.short:  # separate files, one per head seed, so the seeds can run in parallel
        for seed, d in new.groupby("head_seed"):
            d.to_csv(OUT / f"episodes_short_s{seed}.csv", index=False)
        return
    if args.merge:
        new, ceil_new = _merge(new, ceil_new)
    new.to_csv(OUT / "episodes.csv", index=False)
    ceil_new.to_csv(OUT / "ceilings.csv", index=False)


def _merge(new: pd.DataFrame, ceil_new: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace the re-run policies in the existing CSVs; report how far re-run values moved (should be 0)."""
    key = ["head_seed", "loc", "start"]
    old = pd.read_csv(OUT / "episodes.csv", dtype={"loc": str})
    new["loc"] = new["loc"].astype(str)
    for p in sorted(set(new.policy) & set(old.policy)):
        a = old[old.policy == p].set_index(key).score
        b = new[new.policy == p].set_index(key).score
        d = (a - b.reindex(a.index)).abs()
        print(f"re-run {p}: max |Δscore| vs previous run = {d.max():.6f} over {d.notna().sum()} episodes", flush=True)
    merged = pd.concat([old[~old.policy.isin(set(new.policy))], new], ignore_index=True)
    old_c = pd.read_csv(OUT / "ceilings.csv", dtype={"loc": str})
    ceil_new["loc"] = ceil_new["loc"].astype(str)
    if len(old_c) == len(ceil_new):
        j = old_c.merge(ceil_new, on=key, suffixes=("_old", ""))
        for c in [c for c in old_c.columns if c.startswith("ceil_")]:
            print(f"ceiling {c}: max |Δ| vs previous run = {(j[c + '_old'] - j[c]).abs().max():.6f}", flush=True)
    else:
        sys.exit("ceilings.csv covers different starts than this run; re-run without --merge")
    return merged, ceil_new


# ------------------------------------------------------------------ analysis
def _per_episode(df, policy):
    """Score per (loc, start), averaged over head seeds."""
    d = df[df.policy == policy].groupby(["loc", "start"], as_index=False).agg(
        score=("score", "mean"), raw=("raw_score", "mean"), steps=("steps", "mean"), moves=("moves", "mean"),
        junction=("junction", "first"))
    return d.sort_values(["loc", "start"]).reset_index(drop=True)


def _ci(values, clusters):
    m, lo, hi = cluster_bootstrap_ci(values, clusters, n_boot=2000)
    return f"{m:.0f} [{lo:.0f}, {hi:.0f}]"


def _sci(values, clusters):
    m, lo, hi = cluster_bootstrap_ci(np.asarray(values, dtype=float), np.asarray(clusters), n_boot=2000)
    return f"{m:+.0f} [{lo:+.0f}, {hi:+.0f}]"


def _pooled_median_km(df, policy):
    """Median distance over every (head seed, loc, start) run, not a median of per-episode medians."""
    return float(df[df.policy == policy].distance_km.median())


def _seed_range(df, policy):
    ms = df[df.policy == policy].groupby("head_seed").score.mean()
    return f"{ms.min():.0f}–{ms.max():.0f}"


def analyse(args) -> None:
    eps = pd.read_csv(OUT / "episodes.csv", dtype={"loc": str, "views": str})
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
         "Forced-commit score is the headline; raw (benchmark-rules) is the same unless a policy timed out. "
         "Median km is pooled over every (head seed, location, start) run.",
         f"Confidence stop and oracle tie-break use α = {ALPHA:.3f}, β = {BETA:.2f} (`--fusion {args.fusion}`).", "",
         "## Policies (evaluation half)", "",
         "| Policy | Score | Single-road | Junction | Raw | Median km | Steps | Moves | Seed range |",
         "|---|---|---|---|---|---|---|---|---|"]
    for label, p in main:
        d = _per_episode(ev, p)
        sr, jn = d[~d.junction], d[d.junction]
        L.append(f"| {label} | {_ci(d.score, d['loc'])} | {_ci(sr.score, sr['loc'])} | {_ci(jn.score, jn['loc'])} | "
                 f"{d.raw.mean():.0f} | {_pooled_median_km(ev, p):.0f} | {d.steps.mean():.1f} | {d.moves.mean():.1f} | {_seed_range(ev, p)} |")

    ceil_cols = [c for c in ceil.columns if c.startswith("ceil_")]
    ce = ceil[ceil.split == "eval"].groupby(["loc", "start"], as_index=False).agg(
        **{c: (c, "mean") for c in ceil_cols}, junction=("junction", "first"))
    L += ["", "## Headroom ceilings (privileged, no step budget, evaluation half)", "",
          "| Ceiling | Score | Single-road | Junction |", "|---|---|---|---|"]
    for label, col in [("All 8 views at the start node", "ceil_start_all8"),
                       ("Best single view anywhere in the graph", "ceil_best_single_view"),
                       ("All views in the graph pooled", "ceil_all_views"),
                       ("Road-axis views pooled (0° to an edge; post hoc)", "ceil_axis_views"),
                       ("Side views pooled (90° to every edge; post hoc)", "ceil_side_views")]:
        if col not in ce:
            continue
        c = ce.dropna(subset=[col])
        sr, jn = c[~c.junction], c[c.junction]
        L.append(f"| {label} | {_ci(c[col], c['loc'])} | {_ci(sr[col], sr['loc'])} | {_ci(jn[col], jn['loc'])} |")

    ran = set(eps.policy)

    def has(name):
        return name in ran or name in ce.columns

    def series(name):
        """Per-episode (loc, start) score for a policy or a ceiling column."""
        if name.startswith("ceil_"):
            return ce[["loc", "start", name, "junction"]].rename(columns={name: "score"}).dropna(subset=["score"])
        return _per_episode(ev, name)[["loc", "start", "score", "junction"]]

    def paired(a, b, c=None, d=None):
        """Episodes common to all series; value a − b (or (a − b) − (c − d))."""
        j = series(a).merge(series(b)[["loc", "start", "score"]], on=["loc", "start"], suffixes=("", "_b"))
        j["x"] = j.score - j.score_b
        if c is not None:
            k = series(c).merge(series(d)[["loc", "start", "score"]], on=["loc", "start"], suffixes=("", "_d"))
            k["y"] = k.score - k.score_d
            j = j.merge(k[["loc", "start", "y"]], on=["loc", "start"])
            j["x"] = j.x - j.y
        return j

    def diff(a, b, mask=None, c=None, d=None):
        j = paired(a, b, c, d)
        if mask is not None:
            j = j[j.junction == mask]
        return cluster_bootstrap_ci(j.x.to_numpy(), j["loc"].to_numpy(), n_boot=2000)

    def row(label, a, b, c=None, d=None):
        cells = [diff(a, b, m, c, d) for m in (None, False, True)]
        return cells, f"| {label} | " + " | ".join(f"{m:+.0f} [{lo:+.0f}, {hi:+.0f}]" for m, lo, hi in cells) + " |"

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
        res[label], line = row(label, a, b)
        L.append(line)

    L += _null_section(ev, has, series, paired, row, tuned["frontier"])
    L += _stop_section(ev, ran, row)
    L += _heading_section(ev, has, row)

    # score vs steps for the frontier family (Pareto data)
    L += ["", "## Score vs. steps, frontier explorer (evaluation half)", "",
          "| k | " + " | ".join(f"scan {s}" for s in SCANS) + " |", "|---|" + "---|" * len(SCANS)]
    side = all(f"frontier_side_s1_k{k}" in ran for k in KS)
    if side:
        L[-2] += " scan 1, side-facing (ablation) |"
        L[-1] += "---|"
    for k in KS:
        names = [f"frontier_s{s}_k{k}" for s in SCANS] + ([f"frontier_side_s1_k{k}"] if side else [])
        L.append(f"| {k} | " + " | ".join(
            f"{_per_episode(ev, n).score.mean():.0f} ({_per_episode(ev, n).steps.mean():.0f} st)" for n in names) + " |")
    L += ["", "| τ | " + " | ".join(f"conf. stop scan {s}" for s in (1, 8)) + " |", "|---|---|---|"]
    for tau in TAUS:
        if not all(f"confstop_s{s}_t{tau}" in ran for s in (1, 8)):
            continue  # threshold added to TAUS after this CSV was written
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


def _null_section(ev, has, series, paired, row, frontier) -> list[str]:
    """Post-hoc null controls for the oracle's luck (docs/reviews/Phase2_critique.md point 1)."""
    nulls = [("Donor views, any distance (original)", "null"),
             ("Surrogate truth at a real look-around distance (primary)", "snull"),
             (f"Donor views {BAND_KM[0]:.0f}–{BAND_KM[1]:.0f} km away, other country (cross-check)", "bnull")]
    nulls = [(lab, t) for lab, t in nulls if all(has(f"{p}_{t}") for p in ("oracle_e1", "oracle_e2", "look_around"))]
    if not nulls:
        return []
    L = ["", "## Null controls for oracle luck (post hoc, evaluation half)", "",
         "The oracle picks views using the truth, so part of its gain is picking lucky views. Each null keeps the oracle "
         "but breaks the link between evidence and truth. A null measures luck only in its own score regime: the "
         "original donor null sits where the score curve is flat (donors a median ~8,600 km away), so it understates "
         "luck. The surrogate-truth null keeps the real views and moves the target to a random point at a real "
         "look-around error distance (drawn from the calibration half), so its look-around score should sit near the "
         "real one. The band-donor null covers only locations with a donor in the band.", "",
         "| Null | Locations | Look around | Oracle E1 | Oracle E2 | Luck: E2 − E1 | Real E2 − E1, same episodes "
         "| Luck: E1 − look around |", "|---|---|---|---|---|---|---|---|"]
    j = paired("oracle_e2", "oracle_e1")
    la = series("look_around")
    L.append(f"| None (real truth, real views) | {j['loc'].nunique()} | {la.score.mean():.0f} | "
             f"{series('oracle_e1').score.mean():.0f} | {series('oracle_e2').score.mean():.0f} | — | "
             f"{_sci(j.x, j['loc'])} | — |")
    for lab, t in nulls:
        n = paired(f"oracle_e2_{t}", f"oracle_e1_{t}")
        real = paired("oracle_e2", "oracle_e1").merge(n[["loc", "start"]], on=["loc", "start"])
        n1 = paired(f"oracle_e1_{t}", f"look_around_{t}")
        L.append(f"| {lab} | {n['loc'].nunique()} | {series(f'look_around_{t}').score.mean():.0f} | "
                 f"{series(f'oracle_e1_{t}').score.mean():.0f} | {series(f'oracle_e2_{t}').score.mean():.0f} | "
                 f"{_sci(n.x, n['loc'])} | {_sci(real.x, real['loc'])} | {_sci(n1.x, n1['loc'])} |")
    L += ["", "Luck-corrected movement headroom = (oracle E2 − oracle E1) − (null E2 − null E1), paired per episode:", "",
          "| Null | All | Single-road | Junction |", "|---|---|---|---|"]
    for lab, t in nulls:
        L.append(row(lab, "oracle_e2", "oracle_e1", f"oracle_e2_{t}", f"oracle_e1_{t}")[1])
    L += ["", f"Luck-corrected oracle E2 − tuned frontier ({frontier}) = (oracle E2 − frontier) − (null oracle E2 − null "
          "look around): does the oracle, minus its luck over look-around, still beat the non-privileged explorer?", "",
          "| Null | All | Single-road | Junction |", "|---|---|---|---|"]
    for lab, t in nulls:
        L.append(row(lab, "oracle_e2", frontier, f"oracle_e2_{t}", f"look_around_{t}")[1])

    if has("oracle_e2_null"):  # the original donor null by donor distance (diagnostic)
        world = MapillaryWorld(head_seed=0)
        donor = DonorPanoGraphEnv(world).donor
        cen = {l: location_centroid(world.locations[l]) for l in world.loc_ids}
        dkm = {l: float(haversine_km(*cen[l], *cen[donor[l]])) for l in world.loc_ids}
        n = paired("oracle_e2_null", "oracle_e1_null").merge(paired("oracle_e2", "oracle_e1")[["loc", "start", "x"]],
                                                              on=["loc", "start"], suffixes=("", "_real"))
        n = n.merge(series("look_around_null")[["loc", "start", "score"]].rename(columns={"score": "la_null"}),
                    on=["loc", "start"])
        n["band"] = pd.cut(n["loc"].map(dkm), DONOR_BANDS)
        L += ["", "Original donor null by donor-to-truth distance (diagnostic; the bands are small):", "",
              "| Donor distance | Episodes (locations) | Look around, null | Luck: E2 − E1 | Real E2 − E1, same episodes |",
              "|---|---|---|---|---|"]
        for band, g in n.groupby("band", observed=True):
            L.append(f"| {band.left:.0f}–{band.right:.0f} km | {len(g)} ({g['loc'].nunique()}) | {g.la_null.mean():.0f} | "
                     f"{_sci(g.x, g['loc'])} | {_sci(g.x_real, g['loc'])} |")
    return L


def _stop_section(ev, ran, row) -> list[str]:
    """Confidence stop vs fixed-budget frontier at matched steps (docs/reviews/Phase2_critique.md point 4)."""
    L = ["", "## Confidence stop vs a matched fixed budget (post hoc, evaluation half)", "",
         "Scan-1 confidence stop at each τ against the scan-1 frontier explorer with the smallest fixed budget k that "
         "takes at least as many steps, and against k = 39. Paired per episode; a positive score difference with fewer "
         "steps means the stop dominates.", "",
         "| τ | Stop steps | vs k | k steps | Score: stop − fixed, all | Single-road | Junction |", "|---|---|---|---|---|---|---|"]
    for tau in TAUS:
        name = f"confstop_s1_t{tau}"
        if name not in ran:
            continue
        st = _per_episode(ev, name).steps.mean()
        if st < 5:
            continue
        ks = sorted({min([k for k in KS if k >= st], default=max(KS)), max(KS)})
        for k in ks:
            cells, _ = row("", name, f"frontier_s1_k{k}")
            ksteps = _per_episode(ev, f"frontier_s1_k{k}").steps.mean()
            L.append(f"| {tau} | {st:.1f} | {k} | {ksteps:.1f} | "
                     + " | ".join(f"{m:+.0f} [{lo:+.0f}, {hi:+.0f}]" for m, lo, hi in cells) + " |")
    return L


def _heading_section(ev, has, row) -> list[str]:
    """Post-hoc heading ablation (docs/reviews/Phase2_critique.md point 2)."""
    rows = [("Frontier facing +90° after each move − frontier (k 39)", "frontier_side_s1_k39", "frontier_s1_k39"),
            ("Frontier facing 180° after each move − frontier (k 39)", "frontier_back_s1_k39", "frontier_s1_k39"),
            ("Frontier facing +90° − look around", "frontier_side_s1_k39", "look_around"),
            ("Frontier (k 39) − all views pooled", "frontier_s1_k39", "ceil_all_views"),
            ("Frontier facing +90° − all views pooled", "frontier_side_s1_k39", "ceil_all_views"),
            ("Road-axis views pooled − all views pooled", "ceil_axis_views", "ceil_all_views"),
            ("Side views pooled − all views pooled", "ceil_side_views", "ceil_all_views"),
            ("Road-axis views pooled − side views pooled", "ceil_axis_views", "ceil_side_views")]
    rows = [r for r in rows if has(r[1]) and has(r[2])]
    if not rows:
        return []
    L = ["", "## Heading relative to the road (post hoc ablation, evaluation half)", "",
         "Road axis = the graph's edge bearings at a node. The ablation explorers are the scan-1 frontier explorer with "
         "the camera turned after every move, so they visit the same nodes at the same step cost and see different "
         "headings. Ceilings pool every node's views at that angle (no budget).", "",
         "| Contrast | All | Single-road | Junction |", "|---|---|---|---|"]
    L += [row(*r)[1] for r in rows]
    return L


def main() -> None:
    global ALPHA, BETA, OUT, RESULTS
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--starts", type=int, default=5)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--fusion", choices=("mapillary", "phase1"), default="mapillary",
                    help="(α, β) source for the confidence stop and oracle tie-break")
    ap.add_argument("--tag", default="", help="suffix for the output CSVs and results file")
    ap.add_argument("--policies", nargs="+", default=None, help="fnmatch patterns: run only these policies")
    ap.add_argument("--merge", action="store_true", help="merge the re-run policies into the existing CSVs")
    ap.add_argument("--short", action="store_true",
                    help="run only the H5 follow-up baselines (k = 2-6, confidence stop with minimum steps), into "
                         "episodes_short_s<seed>.csv; use with --fusion phase1")
    args = ap.parse_args()
    if args.short and args.merge:
        sys.exit("--short writes its own files; drop --merge")
    ALPHA, BETA = fusion_params(args.fusion)
    OUT = OUT / args.tag if args.tag else OUT
    RESULTS = EXP / (f"results_{args.tag}.md" if args.tag else "results.md")
    print(f"fusion ({args.fusion}): alpha={ALPHA:.3f} beta={BETA:.2f}")
    if not args.analyse_only:
        run(args)
    if not args.short:
        analyse(args)


if __name__ == "__main__":
    main()
