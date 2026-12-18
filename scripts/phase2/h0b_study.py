"""H0b: semantic headroom. Does moving reveal text clues that the visual cell head (A) misses?

Inputs: ocr_panos.py output (per-node OCR boxes on the full-resolution pano), the cached
per-view cell log-probs, the H2 Mapillary fusion fit (alpha, beta), and a gazetteer built
from OSV-5M *train* place names (city / region / sub-region).

For each episode start (the same 5 starts per location as baseline_study.py) and each
reach d (graph hops from the start), with N_d = nodes within d hops:

    views(d)          A's belief from all 8 headings of every node in N_d (log-linear pooling)
    views+clues(d)    views(d) + sum of log p(clue | cell) over distinct clues read in N_d
    start8+clues(d)   only the start node's 8 views + clues from N_d

Primary quantity (pre-registered in experiments/H0b_semantic/README.md):
    G_sem(d) = score(views+clues(d)) - score(views(d)), at d = 10.
Secondary: R(d) = P(a *correcting* clue within d | A's start-node country is wrong), where
a correcting clue names the true country and excludes A's top country.

Free parameters (OCR acceptance thresholds, clue strength eps) are tuned on the calibration
locations only (--tune), then frozen and applied to the evaluation locations (--eval).

    uv run --extra embed python scripts/phase2/h0b_study.py --tune
    uv run --extra embed python scripts/phase2/h0b_study.py --eval
    uv run --extra embed --extra ocr python scripts/phase2/h0b_study.py --audit calib
    uv run --extra embed python scripts/phase2/h0b_study.py --diagnostic      # exploratory, after --eval
    uv run --extra embed python scripts/phase2/h0b_study.py --diag-robustness # exploratory, after --eval
    uv run --extra embed python scripts/phase2/h0b_study.py --budget-matched  # exploratory, needs logged frontier views

views(d) is a reach-ball ceiling (every node within d hops, all headings), not a budget-limited agent.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import sys
import zipfile
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import OCR, OSV, split_locations  # noqa: E402

from georl.envs.mapillary_env import MapillaryWorld, make_e2  # noqa: E402
from georl.envs.pano_render import view_id  # noqa: E402
from georl.eval.metrics import cluster_bootstrap_ci  # noqa: E402
from georl.geo import haversine_km  # noqa: E402
from georl.rewards.score import geoguessr_score  # noqa: E402
from georl.symbolic import Gazetteer, cell_country_index, clue_loglik, extract_clues, script_counts  # noqa: E402
from georl.symbolic.ocr import choose_read  # noqa: E402

OUT = ROOT / "runs" / "phase2" / "h0b"
EXP = ROOT / "experiments" / "H0b_semantic"
GAZ_CACHE = ROOT / "data" / "gazetteer_osv5m.json"
DS = (0, 1, 2, 5, 10, 20, 999)  # 999 = whole graph
PRIMARY_D = 10
DECISIVE_MAX = 3  # a clue naming <= 3 countries is "decisive"

# Common words that are also OSV-5M place names; they read as place clues far too often.
PLACE_STOP = """
centre center central market plaza hotel motel police school church beach park garden station village river
mount north south east west saint santa santo victoria union mission paradise liberty independence progreso
libertad esperanza providence springs valley bridge castle haven city town villa nueva nuevo grande monte
norte centro rural municipal general national royal little upper lower green white black golden silver
eagle lions stop parking service services shell total texaco energy coffee pizza burger super supermarket
pharmacy bakery restaurant garage motors trans express tours travel welcome entrance office house store
shop sales sport sports auto autos hospital clinic medical dental hostel resort lodge court tower farm
point island lake creek field fields grove hills heights ridge view vista bella bello linda alta bajo
street road avenue drive close place square cross crossing hall mill woods chapel college university
airport closed sale food drink drinks beer wine salon beauty nails kitchen grill homes family friends
power smart first grand palace gardens central bank money cash phone mobile water shoes fashion style
paint motor motors tyres tires parts repair wash glass steel construction electric solar print media
toyota honda mazda subaru mitsubishi samsung hyundai nokia volvo bosch michelin castrol mobil chevron
caltex puma adidas canon heineken carlsberg tuborg corona modelo lipton nestle vodafone orange claro
movistar digicel airtel safaricom mercedes renault peugeot citroen nissan suzuki yamaha kawasaki
paris london milano milan tokyo volcano price trang
""".split()  # last line: added from the calibration audit (shop names / Vietnamese syllables)


# ------------------------------------------------------------------ parameters
@dataclass(frozen=True)
class Params:
    tau_conf: float = 0.5  # min confidence of the chosen read to use it at all
    tau_script: float = 0.8  # min confidence for a non-Latin script read
    script_margin: float = 0.3  # ... and its lead over the best read in a *different* non-Latin script
    eps: float = 0.1  # log p(clue | cell outside the clue's countries) = log eps
    gazetteer: bool = True
    min_script_chars: int = 2  # letters a non-Latin script needs in one read to count


GRID = {
    "tau_conf": [0.3, 0.5, 0.7, 0.9],
    "tau_script": [0.6, 0.8, 0.95],
    "script_margin": [0.0, 0.3],
    "eps": [0.01, 0.05, 0.2],
    "gazetteer": [False, True],
    "min_script_chars": [2, 3],
}


def accepted_text(box: dict, p: Params) -> str | None:
    """The read of one box that clue extraction may use, or None."""
    reads = {k: (t, c) for k, (t, c) in box.get("reads", {}).items()}
    if not reads:
        return None
    reader, text, conf = choose_read(reads)
    if conf < p.tau_conf:
        return None
    scripts = {s for s in script_counts(text) if s != "LATIN"}
    if not scripts:
        return text
    rival = max((c for k, (t, c) in reads.items() if k != reader
                 and ({s for s in script_counts(t) if s != "LATIN"} - scripts)), default=0.0)
    if conf >= p.tau_script and conf - rival >= p.script_margin:
        return text
    lat = reads.get("latin")  # the non-Latin claim failed: fall back to the Latin read
    return lat[0] if lat and lat[1] >= p.tau_conf else None


# ------------------------------------------------------------------ data
def load_gazetteer() -> Gazetteer:
    if GAZ_CACHE.exists():
        names = json.loads(GAZ_CACHE.read_text(encoding="utf-8"))
    else:
        m = pd.read_parquet(OSV / "meta_train.parquet", columns=["country", "region", "sub-region", "city"])
        names: dict[str, set] = {}
        for col in ("city", "region", "sub-region"):
            for name, cc in m[[col, "country"]].dropna().drop_duplicates().itertuples(index=False):
                names.setdefault(str(name), set()).add(str(cc))
        names = {k: sorted(v) for k, v in names.items()}
        GAZ_CACHE.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    return Gazetteer(names, min_len=5, max_countries=5, stop=PLACE_STOP)


def load_ocr(loc: str) -> tuple[dict[str, list[dict]], dict]:
    nodes, info = {}, {"errors": 0, "orig_w": []}
    path = OCR / f"{loc}.jsonl"
    if not path.exists():
        return nodes, {"missing": True}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("error"):
            info["errors"] += 1
            continue
        nodes[r["node"]] = r["boxes"]
        info["orig_w"].append(r["orig_w"])
    return nodes, info


def node_clues(ocr_nodes: dict[str, list[dict]], p: Params, gaz: Gazetteer | None) -> dict[str, list]:
    out = {}
    for nid, boxes in ocr_nodes.items():
        cl = []
        for b in boxes:
            t = accepted_text(b, p)
            if t:
                cl += extract_clues(t, gaz if p.gazetteer else None, p.min_script_chars)
        out[nid] = cl
    return out


def hops(graph, start: str) -> dict[str, int]:
    dist, q = {start: 0}, deque([start])
    while q:
        n = q.popleft()
        for m, _ in graph.neighbors(n):
            if m not in dist:
                dist[m] = dist[n] + 1
                q.append(m)
    return dist


# ------------------------------------------------------------------ visual side (seed-dependent)
def visual_table(locs: list[str], seeds: list[int], n_starts: int, alpha: float, beta: float) -> dict:
    """Per (seed, loc, start): start node, hop distances, true-cell scores, and per-d pooled logits."""
    tab = {}
    for seed in seeds:
        world = MapillaryWorld(head_seed=seed)
        env = make_e2(world, 40)
        for loc in locs:
            L = world.locations[loc]
            node_sum, node_n = {}, {}
            for n in L.graph.nodes:
                lps = [world.view_logp(view_id(n, h, 1.0)) for h in L.headings]
                lps = [x for x in lps if x is not None]
                node_sum[n], node_n[n] = np.sum(lps, axis=0), len(lps)
            for k in range(n_starts):
                obs = env.reset_to(loc, seed=int(loc) * 1000 + k)
                start = obs.node_id
                d = hops(L.graph, start)
                t = L.graph.nodes[start]
                S = geoguessr_score(haversine_km(t.lat, t.lon, world.cells[:, 0], world.cells[:, 1]))
                logits = {}
                for D in DS:
                    ns = [n for n, h in d.items() if h <= D]
                    tot = sum(node_n[n] for n in ns)
                    logits[D] = (alpha / tot**beta * np.sum([node_sum[n] for n in ns], axis=0)).astype(np.float32)
                start8 = (alpha / node_n[start] ** beta * node_sum[start]).astype(np.float32)
                tab[(seed, loc, k)] = {"start": start, "hops": d, "S": S.astype(np.float32),
                                       "logits": logits, "start8": start8}
        keys = world.cell_keys
    return {"tab": tab, "cell_keys": keys}


def _country_top(logits: np.ndarray, cell_country: np.ndarray, n_countries: int) -> int:
    p = np.exp(logits - logits.max())
    return int(np.argmax(np.bincount(cell_country, weights=p, minlength=n_countries)))


def evaluate(vis: dict, clues_by_loc: dict, truth_country: dict, p: Params) -> pd.DataFrame:
    cell_country, countries = cell_country_index(vis["cell_keys"])
    pos = {c: i for i, c in enumerate(countries)}
    rows = []
    for (seed, loc, k), v in vis["tab"].items():
        tc = truth_country[loc]
        a_top = _country_top(v["start8"], cell_country, len(countries))
        a_wrong = countries[a_top] != tc
        nc = clues_by_loc[loc]
        S = v["S"]
        for D in DS:
            cl = [c for n, h in v["hops"].items() if h <= D for c in nc.get(n, [])]
            uniq = {c.key: c for c in cl}.values()
            ll = clue_loglik(uniq, cell_country, countries, p.eps).astype(np.float32)
            correct = [c for c in uniq if tc in c.countries]
            rows.append({
                "seed": seed, "loc": loc, "start": k, "d": D, "a_wrong": a_wrong,
                "n_clues": len(uniq), "any_correct": bool(correct),
                "decisive": any(len(c.countries) <= DECISIVE_MAX for c in correct),
                "correcting": any(countries[a_top] not in c.countries for c in correct),
                "misleading": any(tc not in c.countries and any(x in pos for x in c.countries) for c in uniq),
                "s_views": float(S[np.argmax(v["logits"][D])]),
                "s_views_clues": float(S[np.argmax(v["logits"][D] + ll)]),
                "s_start8": float(S[np.argmax(v["start8"])]),
                "s_start8_clues": float(S[np.argmax(v["start8"] + ll)]),
            })
    return pd.DataFrame(rows)


def ci(df: pd.DataFrame, col: str) -> tuple[float, float, float]:
    return cluster_bootstrap_ci(df[col].astype(float).to_numpy(), df["loc"].to_numpy(), n_boot=4000)


def fmt(t) -> str:
    return f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"


def pct(t) -> str:
    return f"{100 * t[0]:.1f}% [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"


# ------------------------------------------------------------------ driver
def setup(split: str, n: int | None, seeds, n_starts):
    world0 = MapillaryWorld(head_seed=0)
    calib, ev = split_locations(world0.loc_ids)
    locs = calib if split == "calib" else ev
    locs = [l for l in (locs[:n] if n else locs) if (OCR / f"{l}.jsonl").exists()]
    if not locs:
        sys.exit(f"no OCR output for the {split} split; run ocr_panos.py first")
    from baseline_study import fusion_params

    alpha, beta = fusion_params("mapillary")
    print(f"{split}: {len(locs)} locations with OCR; alpha={alpha:.3f} beta={beta:.2f}", flush=True)
    vis = visual_table(locs, seeds, n_starts, alpha, beta)
    ocr = {l: load_ocr(l) for l in locs}
    truth = {l: world0.locations[l].country for l in locs}
    return locs, vis, ocr, truth


def tune(args) -> Params:
    locs, vis, ocr, truth = setup("calib", args.n_calib, args.seeds, args.starts)
    gaz = load_gazetteer()
    res = []
    keys = list(GRID)
    for combo in itertools.product(*GRID.values()):
        p = Params(**dict(zip(keys, combo)))
        clues = {l: node_clues(ocr[l][0], p, gaz) for l in locs}
        df = evaluate(vis, clues, truth, p)
        x = df[df.d == PRIMARY_D]
        res.append({**asdict(p), "s_views_clues": x.s_views_clues.mean(), "g_sem": (x.s_views_clues - x.s_views).mean(),
                    "misleading": x.misleading.mean(), "correcting": x[x.a_wrong].correcting.mean()})
    # objective: calibration G_sem (to the point); ties -> fewer misleading clues, then more correcting ones
    r = pd.DataFrame(res).assign(g_round=lambda t: t.g_sem.round(0))
    r = r.sort_values(["g_round", "misleading", "correcting"], ascending=[False, True, False]).drop(columns="g_round")
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / "tune_calib.csv", index=False)
    cast = {"gazetteer": bool, "min_script_chars": int}
    best = Params(**{k: cast.get(k, float)(v) for k, v in r.iloc[0][keys].items()})
    (OUT / "params.json").write_text(json.dumps(asdict(best), indent=1), encoding="utf-8")
    print(r.head(10).to_string(index=False))
    print(f"frozen -> {OUT / 'params.json'}: {best}")
    return best


def report(args) -> None:
    pfile = OUT / "params.json"
    if not pfile.exists():
        sys.exit("run --tune first (parameters are fixed on the calibration split)")
    p = Params(**json.loads(pfile.read_text(encoding="utf-8")))
    split = "eval" if args.eval else "calib"
    locs, vis, ocr, truth = setup(split, args.n_eval if args.eval else args.n_calib, args.seeds, args.starts)
    gaz = load_gazetteer()
    clues = {l: node_clues(ocr[l][0], p, gaz) for l in locs}
    df = evaluate(vis, clues, truth, p)
    df.to_csv(OUT / f"rows_{split}.csv", index=False)
    write_results(df, clues, ocr, truth, p, split, locs)


def write_results(df, clues, ocr, truth, p, split, locs) -> None:
    L = [f"# H0b results ({split} split)", "",
         f"{len(locs)} locations x {df.start.nunique()} starts x {df.seed.nunique()} head seeds. "
         f"Frozen parameters (tuned on calibration): `{asdict(p)}`.", ""]
    L += ["## Score with clues (mean over episodes, 95% cluster-bootstrap CI over locations)", "",
          "| reach d (hops) | views(d) | views+clues(d) | G_sem(d) | start8 | start8+clues(d) | clue gain at start8 |",
          "|---|---|---|---|---|---|---|"]
    for D in DS:
        x = df[df.d == D].assign(g=lambda t: t.s_views_clues - t.s_views, g8=lambda t: t.s_start8_clues - t.s_start8)
        L.append(f"| {'all' if D == 999 else D} | {x.s_views.mean():.0f} | {x.s_views_clues.mean():.0f} | {fmt(ci(x, 'g'))} "
                 f"| {x.s_start8.mean():.0f} | {x.s_start8_clues.mean():.0f} | {fmt(ci(x, 'g8'))} |")
    L += ["", "## Clue presence within reach", "",
          "`correcting | A wrong`: among starts where A's start-node country is wrong, a clue names the true country "
          "and excludes A's. `misleading`: some clue excludes the true country.", "",
          "| d | any clue | correct clue | decisive correct (<=3 countries) | correcting given A wrong | misleading |",
          "|---|---|---|---|---|---|"]
    for D in DS:
        x = df[df.d == D].assign(any=lambda t: t.n_clues > 0)
        L.append(f"| {'all' if D == 999 else D} | {pct(ci(x, 'any'))} | {pct(ci(x, 'any_correct'))} | {pct(ci(x, 'decisive'))} "
                 f"| {pct(ci(x[x.a_wrong], 'correcting'))} | {pct(ci(x, 'misleading'))} |")
    a_wrong = df[df.d == 0].a_wrong.mean()
    L += ["", f"A's start-node country is wrong in {100 * a_wrong:.1f}% of episodes.", ""]

    # clue precision by kind, counted once per (location, kind, value)
    L += ["## Clue precision by kind (distinct clues per location)", "",
          "| kind | clues | names true country | median countries named |", "|---|---|---|---|"]
    per = {}
    for loc in locs:
        seen = {}
        for cl in clues[loc].values():
            for c in cl:
                seen[c.key] = c
        for c in seen.values():
            per.setdefault(c.kind, []).append((truth[loc] in c.countries, len(c.countries)))
    for kind, v in sorted(per.items(), key=lambda kv: -len(kv[1])):
        ok = np.mean([a for a, _ in v])
        L.append(f"| {kind} | {len(v)} | {100 * ok:.0f}% | {np.median([b for _, b in v]):.0f} |")
    w = [x for l in locs for x in ocr[l][1].get("orig_w", [])]
    L += ["", f"Pano resolution: median original width {np.median(w):.0f} px; "
          f"{100 * np.mean(np.asarray(w) < 4096):.0f}% of nodes below 4096 px; "
          f"{sum(ocr[l][1].get('errors', 0) for l in locs)} nodes failed to download.", ""]

    x = df[df.d == PRIMARY_D]
    g = ci(x.assign(g=x.s_views_clues - x.s_views), "g")
    r = ci(x[x.a_wrong], "correcting")
    if g[1] > 100 or r[1] > 0.20:
        verdict = "LARGE"
    elif g[2] < 50 and r[2] < 0.10:
        verdict = "SMALL"
    else:
        verdict = "INCONCLUSIVE"
    L += ["## Pre-registered verdict", "",
          f"At d = {PRIMARY_D}: G_sem = {fmt(g)}; R = {pct(r)} -> **{verdict}** "
          "(large: G_sem CI low > +100 or R CI low > 20%; small: G_sem CI high < +50 and R CI high < 10%).", ""]
    EXP.mkdir(parents=True, exist_ok=True)
    out = EXP / f"results{'' if split == 'eval' else '_calib'}.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")


def diagnostic(args) -> None:
    """Exploratory, NOT part of the pre-registered test: how much of the gap is OCR precision?

    Re-scores the eval split with (a) the frozen clues, (b) script clues dropped, and (c) only the clues that
    name the true country (a perfect-precision upper bound with the same recall). Writes results_diagnostic.md.
    """
    p = Params(**json.loads((OUT / "params.json").read_text(encoding="utf-8")))
    locs, vis, ocr, truth = setup("eval", args.n_eval, args.seeds, args.starts)
    gaz = load_gazetteer()
    clues = {l: node_clues(ocr[l][0], p, gaz) for l in locs}
    variants = {
        "frozen clues (pre-registered)": clues,
        "script clues dropped": {l: {n: [c for c in cl if c.kind != "script"] for n, cl in nc.items()}
                                 for l, nc in clues.items()},
        "only clues naming the true country (precision oracle)":
            {l: {n: [c for c in cl if truth[l] in c.countries] for n, cl in nc.items()} for l, nc in clues.items()},
    }
    L = ["# H0b diagnostic (eval split, exploratory)", "",
         "Not part of the pre-registered test. Asks how much of the clue gain is lost to OCR precision: the "
         "precision oracle keeps the pipeline's recall but discards every clue that excludes the true country, "
         "so it is an upper bound on what better precision alone could add.", "",
         "| variant | G_sem(10) | G_sem(all) | start8 gain(10) | correcting given A wrong (10) | misleading (10) |",
         "|---|---|---|---|---|---|"]
    for name, cl in variants.items():
        df = evaluate(vis, cl, truth, p)
        g = df.assign(g=lambda t: t.s_views_clues - t.s_views, g8=lambda t: t.s_start8_clues - t.s_start8)
        x10, xa = g[g.d == PRIMARY_D], g[g.d == 999]
        L.append(f"| {name} | {fmt(ci(x10, 'g'))} | {fmt(ci(xa, 'g'))} | {fmt(ci(x10, 'g8'))} "
                 f"| {pct(ci(x10[x10.a_wrong], 'correcting'))} | {pct(ci(x10, 'misleading'))} |")
        print(L[-1], flush=True)
    dest = ROOT / "experiments" / "H0b_semantic" / "results_diagnostic.md"
    dest.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("->", dest)


UNSUPPORTED_SCRIPT_CC = ("GR", "IL", "GE", "KH", "LA", "LK", "BT")  # no EasyOCR model for their script (README)
EPS_SWEEP = (0.2, 0.05, 0.01, 1e-4)  # 1e-4 is close to a hard country filter


def _with_eps(p: Params, eps: float) -> Params:
    return Params(**{**asdict(p), "eps": eps})


def _gsem_row(df: pd.DataFrame) -> tuple[str, str, str, str]:
    g = df.assign(g=lambda t: t.s_views_clues - t.s_views, g8=lambda t: t.s_start8_clues - t.s_start8)
    x = g[g.d == PRIMARY_D]
    return fmt(ci(x, "g")), fmt(ci(x, "g8")), pct(ci(x[x.a_wrong], "correcting")), pct(ci(x, "misleading"))


def robustness(args) -> None:
    """Exploratory, NOT part of the pre-registered test: is the H0b result robust, and what drives it?

    Added after the external review (docs/Phase2_critique.md, point 3). Writes results_robustness.md with
    (1) per-location concentration of G_sem(10), (2) an eps sweep for the frozen clues and the precision oracle,
    (3) every parameter setting that tied with the frozen one on calibration, re-scored on eval, and
    (4) the composition of the calibration and evaluation locations.
    """
    p = Params(**json.loads((OUT / "params.json").read_text(encoding="utf-8")))
    locs, vis, ocr, truth = setup("eval", args.n_eval, args.seeds, args.starts)
    gaz = load_gazetteer()
    clues = {l: node_clues(ocr[l][0], p, gaz) for l in locs}
    oracle = {l: {n: [c for c in cl if truth[l] in c.countries] for n, cl in nc.items()} for l, nc in clues.items()}
    df = evaluate(vis, clues, truth, p)
    L = ["# H0b robustness (eval split, exploratory)", "",
         "Not part of the pre-registered test. Added after the external review (`docs/Phase2_critique.md`, point 3). "
         f"`views(d)` is a **reach-ball ceiling**: all 8 headings of every node within d hops, pooled. It is not a "
         f"budget-40 agent. Frozen parameters: `{asdict(p)}`.", ""]

    # (1) concentration
    x = df[df.d == PRIMARY_D].assign(g=lambda t: t.s_views_clues - t.s_views)
    per_loc = x.groupby("loc").agg(g=("g", "mean"), views=("s_views", "mean"), clued=("s_views_clues", "mean"))
    nz = per_loc[per_loc.g.abs() > 1e-6].sort_values("g", ascending=False)
    total = per_loc.g.sum()
    top3 = nz.g.head(3).sum()
    seed0 = {k: v for k, v in vis["tab"].items() if k[0] == args.seeds[0]}
    L += ["## 1. Where G_sem(10) comes from", "",
          f"{len(nz)} of {len(per_loc)} locations have a non-zero G_sem(10) ({(nz.g > 0).sum()} positive, "
          f"{(nz.g < 0).sum()} negative); the other {len(per_loc) - len(nz)} contribute exactly 0. "
          f"The top 3 give {100 * top3 / total:.0f}% of the summed gain ({top3:.0f} of {total:.0f}). "
          "At this sample size the G_sem CI mostly describes these few locations.", "",
          "| loc | country | G_sem(10), mean over starts × seeds | views(10) → views+clues(10) | clues within 10 hops of any start |",
          "|---|---|---|---|---|"]
    for loc, r in nz.iterrows():
        keys = sorted({f"{c.kind}:{c.value}" for (s, l, k), v in seed0.items() if l == loc
                       for n, h in v["hops"].items() if h <= PRIMARY_D for c in clues[loc].get(n, [])})
        shown = ", ".join(keys[:6]) + (f", … (+{len(keys) - 6})" if len(keys) > 6 else "")
        L.append(f"| {loc} | {truth[loc]} | {r.g:+.0f} | {r.views:.0f} → {r.clued:.0f} | {shown} |")

    # (2) eps sweep
    L += ["", "## 2. Clue strength ε", "",
          "ε is the likelihood a clue gives to cells outside its countries; 1e-4 is close to a hard country filter.", "",
          "| clues | ε | G_sem(10) | start8 gain(10) | correcting given A wrong (10) | misleading (10) |",
          "|---|---|---|---|---|---|"]
    for name, cl in (("frozen", clues), ("precision oracle", oracle)):
        for e in EPS_SWEEP:
            g, g8, rr, mis = _gsem_row(evaluate(vis, cl, truth, _with_eps(p, e)))
            L.append(f"| {name} | {e:g} | {g} | {g8} | {rr} | {mis} |")
            print(L[-1], flush=True)

    # (3) settings tied on calibration
    tc = pd.read_csv(OUT / "tune_calib.csv")
    keys = list(GRID)
    top = tc.iloc[0]
    tied = tc[(tc.g_sem.round(0) == round(top.g_sem)) & np.isclose(tc.misleading, top.misleading)
              & np.isclose(tc.correcting, top.correcting)]
    cast = {"gazetteer": bool, "min_script_chars": int}
    L += ["", "## 3. Settings tied with the frozen one on calibration", "",
          f"{len(tied)} settings tie on every calibration criterion (G_sem to the point, misleading, correcting); "
          "the frozen one won by grid order. Each re-scored on eval:", "",
          "| tau_conf | tau_script | script_margin | eps | gazetteer | min_script_chars | G_sem(10) | start8 gain(10) "
          "| correcting given A wrong (10) | misleading (10) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in tied.iterrows():
        q = Params(**{k: cast.get(k, float)(r[k]) for k in keys})
        cl = {l: node_clues(ocr[l][0], q, gaz) for l in locs}
        g, g8, rr, mis = _gsem_row(evaluate(vis, cl, truth, q))
        L.append(f"| {q.tau_conf:g} | {q.tau_script:g} | {q.script_margin:g} | {q.eps:g} | {q.gazetteer} "
                 f"| {q.min_script_chars} | {g} | {g8} | {rr} | {mis} |")
        print(L[-1], flush=True)

    # (4) composition, from the pre-registered row files
    world0 = MapillaryWorld(head_seed=0)
    cell_cc = {k.split("|")[0] for k in world0.cell_keys}
    L += ["", "## 4. Calibration vs evaluation locations", "",
          "| split | locations | unsupported-script countries | countries with no geocell | start8 | views(10) | A's start country wrong |",
          "|---|---|---|---|---|---|---|"]
    for split in ("calib", "eval"):
        f = OUT / f"rows_{split}.csv"
        if not f.exists():
            continue
        rows = pd.read_csv(f, dtype={"loc": str})
        ls = sorted(rows["loc"].unique())
        cc = Counter(world0.locations[l].country for l in ls)
        uns = {c: n for c, n in cc.items() if c in UNSUPPORTED_SCRIPT_CC}
        nocell = {c: n for c, n in cc.items() if c not in cell_cc}
        r10, r0 = rows[rows.d == PRIMARY_D], rows[rows.d == 0]
        fmt_cc = lambda d: f"{sum(d.values())} ({', '.join(f'{c} {n}' for c, n in sorted(d.items()))})" if d else "0"
        L.append(f"| {split} | {len(ls)} | {fmt_cc(uns)} | {fmt_cc(nocell)} | {r10.s_start8.mean():.0f} "
                 f"| {r10.s_views.mean():.0f} | {100 * r0.a_wrong.mean():.0f}% |")
    L += ["", "No clue can raise the true country's cells for a location whose country has no geocell; "
          "the nearest-cell truth still scores, but country-level evidence cannot help there."]
    dest = EXP / "results_robustness.md"
    dest.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("->", dest)


def budget_matched(args) -> None:
    """Exploratory, NOT part of the pre-registered test: clue gain for the actual budget-40 agent.

    Uses the view sequences of the H0a frontier explorer (`frontier_s1_k39`, logged in
    runs/phase2/baselines/episodes.csv) on the H0b evaluation locations. The agent's belief is its own
    pooled views (Mapillary alpha, beta); clues are added from (a) text inside the views it actually took
    (box yaw within half the 90° FOV of a seen heading at that node) or (b) the whole pano of every node it
    visited (optimistic: text from headings it never looked at). Writes results_budget_matched.md.
    """
    from baseline_study import OUT as BASE_OUT, fusion_params

    p = Params(**json.loads((OUT / "params.json").read_text(encoding="utf-8")))
    alpha, beta = fusion_params("mapillary")
    world0 = MapillaryWorld(head_seed=0)
    _, ev = split_locations(world0.loc_ids)
    locs = [l for l in ev if (OCR / f"{l}.jsonl").exists()]
    if args.n_eval:
        locs = locs[: args.n_eval]
    eps = pd.read_csv(BASE_OUT / "episodes.csv", dtype={"loc": str, "views": str})
    eps = eps[(eps.policy == "frontier_s1_k39") & eps["loc"].isin(locs) & eps.head_seed.isin(args.seeds)]
    if eps.views.isna().any() or eps.empty:
        sys.exit("frontier_s1_k39 view sequences missing; re-run baseline_study.py with --policies frontier_s1_k39 --merge")
    gaz = load_gazetteer()
    # per node: [(yaw, clues)] for each box with an accepted read
    boxes = {}
    for l in locs:
        nodes, _ = load_ocr(l)
        boxes[l] = {nid: [(b["yaw"], extract_clues(t, gaz if p.gazetteer else None, p.min_script_chars))
                          for b in bl if (t := accepted_text(b, p))] for nid, bl in nodes.items()}
    truth_cc = {l: world0.locations[l].country for l in locs}
    rows, mism = [], 0.0
    for seed in sorted(eps.head_seed.unique()):
        world = MapillaryWorld(head_seed=int(seed))
        cell_country, countries = cell_country_index(world.cell_keys)
        for r in eps[eps.head_seed == seed].itertuples(index=False):
            L = world.locations[r.loc]
            vids = list(dict.fromkeys(r.views.split(";")))  # each view counts once, as in BeliefGuessProvider
            seen = [parse_view(v) for v in vids]
            start = seen[0][0]
            t = L.graph.nodes[start]
            S = geoguessr_score(haversine_km(t.lat, t.lon, world.cells[:, 0], world.cells[:, 1]))
            lps = [world.view_logp(v) for v in vids]
            logits = alpha / len(lps) ** beta * np.sum(lps, axis=0)
            heads = {}
            for n, h in seen:
                heads.setdefault(n, set()).add(h)
            in_view, whole = {}, {}
            for n, hs in heads.items():
                for yaw, cl in boxes[r.loc].get(n, []):
                    for c in cl:
                        whole[c.key] = c
                        if any(abs((yaw - h + 180.0) % 360.0 - 180.0) <= 45.0 for h in hs):
                            in_view[c.key] = c
            s_agent = float(S[np.argmax(logits)])
            mism = max(mism, abs(s_agent - r.score))
            row = {"seed": int(seed), "loc": r.loc, "start": r.start, "s_agent": s_agent}
            for name, cl in (("view", in_view), ("pano", whole)):
                ll = clue_loglik(cl.values(), cell_country, countries, p.eps).astype(np.float32)
                tc = truth_cc[r.loc]
                row |= {f"s_{name}": float(S[np.argmax(logits + ll)]), f"any_{name}": bool(cl),
                        f"correct_{name}": any(tc in c.countries for c in cl.values()),
                        f"misleading_{name}": any(tc not in c.countries for c in cl.values())}
            rows.append(row)
    df = pd.DataFrame(rows)
    print(f"recomputed agent score vs logged episode score: max |Δ| = {mism:.4f}", flush=True)
    df.to_csv(OUT / "rows_budget_matched.csv", index=False)
    reach = pd.read_csv(OUT / "rows_eval.csv", dtype={"loc": str})
    reach = reach[(reach.d == PRIMARY_D) & reach["loc"].isin(locs)]
    L = ["# H0b: clue gain for the budget-40 frontier agent (eval split, exploratory)", "",
         "Not part of the pre-registered test (added after the external review, `docs/Phase2_critique.md` point 3). "
         f"{df['loc'].nunique()} evaluation locations × {df.start.nunique()} starts × {df.seed.nunique()} head seeds; the "
         "agent is the H0a frontier explorer (`frontier_s1_k39`: one heading per node, 39 steps, ~38 nodes). Its belief "
         "is its own pooled views; clues use the frozen H0b parameters. The pre-registered G_sem(10) is the same "
         "quantity on top of the 10-hop reach-ball ceiling.", "",
         "| Agent | Visual score | + clues | Clue gain | Any clue | Clue naming the true country | Misleading clue |",
         "|---|---|---|---|---|---|---|"]
    for name, lab in (("view", "Frontier agent, text inside the views it took"),
                      ("pano", "Frontier agent, whole pano at every visited node (optimistic)")):
        g = df.assign(g=df[f"s_{name}"] - df.s_agent)
        L.append(f"| {lab} | {df.s_agent.mean():.0f} | {df[f's_{name}'].mean():.0f} | {fmt(ci(g, 'g'))} | "
                 f"{pct(ci(df, f'any_{name}'))} | {pct(ci(df, f'correct_{name}'))} | {pct(ci(df, f'misleading_{name}'))} |")
    rg = reach.assign(g=reach.s_views_clues - reach.s_views, any=reach.n_clues > 0)
    L.append(f"| Reach-ball ceiling, d = 10 (pre-registered G_sem) | {reach.s_views.mean():.0f} | {reach.s_views_clues.mean():.0f} "
             f"| {fmt(ci(rg, 'g'))} | {pct(ci(rg, 'any'))} | {pct(ci(rg, 'any_correct'))} | {pct(ci(rg, 'misleading'))} |")
    per = df.assign(g=df.s_view - df.s_agent).groupby("loc").g.mean()
    nz = per[per.abs() > 1e-6].sort_values(ascending=False)
    L += ["", f"Text inside the views taken: {len(nz)} of {len(per)} locations have a non-zero gain "
          f"({(nz > 0).sum()} positive, {(nz < 0).sum()} negative)"
          + (f"; largest: {', '.join(f'{l} {truth_cc[l]} {v:+.0f}' for l, v in nz.head(3).items())}." if len(nz) else "."),
          f"Recomputed visual score matches the logged H0a episodes up to max |Δ| = {mism:.1f} points: the env "
          "scores with WGS-84 geodesics, this script with haversine distances (< 0.5% apart)."]
    dest = EXP / "results_budget_matched.md"
    dest.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("->", dest)


def parse_view(vid: str) -> tuple[str, float]:
    from georl.envs.pano_render import parse_view_id

    node, heading, _ = parse_view_id(vid)
    return node, float(heading)


def audit(args) -> None:
    """Contact sheets of the crops behind accepted clues, for eyeballing OCR precision."""
    from PIL import Image, ImageDraw

    pfile = OUT / "params.json"
    p = Params(**json.loads(pfile.read_text(encoding="utf-8"))) if pfile.exists() else Params()
    world0 = MapillaryWorld(head_seed=0)
    calib, ev = split_locations(world0.loc_ids)
    locs = [l for l in (calib if args.audit == "calib" else ev) if (OCR / f"{l}.jsonl").exists()]
    gaz = load_gazetteer()
    items = []
    for loc in locs:
        nodes, _ = load_ocr(loc)
        zpath = OCR / f"{loc}_crops.zip"
        if not zpath.exists():
            continue
        with zipfile.ZipFile(zpath) as zf:
            have = set(zf.namelist())
            for nid, boxes in nodes.items():
                for b in boxes:
                    t = accepted_text(b, p)
                    cl = extract_clues(t, gaz if p.gazetteer else None, p.min_script_chars) if t else []
                    if cl and b.get("crop") in have:
                        tc = world0.locations[loc].country
                        ok = "Y" if any(tc in c.countries for c in cl) else "N"
                        label = f"{loc} {tc} {ok} | {t[:28]} | " + ",".join(f"{c.kind}:{c.value}" for c in cl)[:60]
                        items.append((Image.open(io.BytesIO(zf.read(b["crop"]))).convert("RGB"), label))
    rng = np.random.default_rng(0)
    rng.shuffle(items)
    OUT.mkdir(parents=True, exist_ok=True)
    per = 24
    paths = []
    for s in range(0, min(len(items), args.audit_n), per):
        chunk = items[s : s + per]
        sheet = Image.new("RGB", (1300, 110 * len(chunk)), "white")
        d = ImageDraw.Draw(sheet)
        for i, (img, label) in enumerate(chunk):
            img.thumbnail((420, 96))
            sheet.paste(img, (5, 110 * i + 5))
            d.text((440, 110 * i + 40), f"#{s + i} {label}", fill="black")
        path = OUT / f"audit_{args.audit}_{s // per}.jpg"
        sheet.save(path, quality=85)
        paths.append(path)
    print(f"{len(items)} clue crops; wrote {len(paths)} sheets: {[str(x) for x in paths]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tune", action="store_true", help="grid-search Params on the calibration split and freeze")
    g.add_argument("--calib-report", action="store_true", help="report the frozen Params on the calibration split")
    g.add_argument("--eval", action="store_true", help="report the frozen Params on the evaluation split")
    g.add_argument("--audit", choices=["calib", "eval"], help="write contact sheets of clue crops")
    g.add_argument("--diagnostic", action="store_true", help="exploratory: OCR-precision variants on the eval split")
    g.add_argument("--budget-matched", action="store_true",
                   help="exploratory: clue gain along the H0a frontier agent's actual views (eval split)")
    g.add_argument("--diag-robustness", action="store_true",
                   help="exploratory: concentration, eps sweep, tied settings, split composition (eval split)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--starts", type=int, default=5)
    ap.add_argument("--n-calib", type=int, default=None)
    ap.add_argument("--n-eval", type=int, default=None)
    ap.add_argument("--audit-n", type=int, default=96)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.tune:
        tune(args)
    elif args.diagnostic:
        diagnostic(args)
    elif args.diag_robustness:
        robustness(args)
    elif args.budget_matched:
        budget_matched(args)
    elif args.audit:
        audit(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
