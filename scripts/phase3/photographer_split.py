"""Do B0/B1, H0a and H5 depend on photographers seen in training? Rules: experiments/photographer_split/README.md

    uv run python scripts/phase3/photographer_split.py osv      # B0, B1 on OSV-5M test
    uv run python scripts/phase3/photographer_split.py mly      # H0a, H5 on the Mapillary locations
    uv run python scripts/phase3/photographer_split.py report   # results.md

Reads saved scores only: nothing is retrained, and the used H5 test split is not re-scored. `osv` and `mly`
are independent and can run at the same time.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from analyse import f, versus_mixture
from common import BASELINES, EXP, EXTENDED_BASELINES, ROOT, RUNS, SHORT_KS, KS, load_baselines, splits
from h5_followup import PRIMARY, compare, table

from georl.eval.metrics import cluster_bootstrap_ci
from georl.geo import haversine_km
from georl.perception.geocells import GeoCells
from georl.rewards.score import geoguessr_score

OSV, MLY, P1 = ROOT / "data" / "osv5m_streetclip", ROOT / "data" / "mapillary", ROOT / "runs" / "phase1"
OUT, DEST = ROOT / "runs" / "photographer_split", EXP / "photographer_split"
DIST_BINS = [0, 2, 5, 10, 25, 100, np.inf]  # km to the nearest training image
N_BOOT = 2000
R_KM = 6371.0088


# ------------------------------------------------------------------ helpers
def xyz(lat, lon) -> np.ndarray:
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def train_meta() -> pd.DataFrame:
    """The 1M cached training images (meta_train.parquet itself lists all 4.9M)."""
    ids = np.concatenate([np.load(p, allow_pickle=True) for p in sorted(OSV.glob("ids_train_*.npy"))]).astype(str)
    m = pd.read_parquet(OSV / "meta_train.parquet", columns=["id", "latitude", "longitude", "creator_username"])
    m = m[m.id.astype(str).isin(set(ids))].drop_duplicates("id")
    assert len(m) == len(ids) == 1_000_000, (len(m), len(ids))
    return m


def tree(m: pd.DataFrame):
    from scipy.spatial import cKDTree

    return cKDTree(xyz(m.latitude, m.longitude))


def nearest_km(t, lat, lon) -> np.ndarray:
    d, _ = t.query(xyz(lat, lon), workers=4)
    return 2 * R_KM * np.arcsin(np.clip(d / 2, 0, 1))


def boot_counts(n: int, rng) -> np.ndarray:
    return np.bincount(rng.integers(0, n, n), minlength=n)


def group_gap(x, seen, ph, n_boot=N_BOOT) -> tuple:
    """unseen mean − seen mean, bootstrap over photographers."""
    x, seen = np.asarray(x, float), np.asarray(seen, bool)
    _, inv = np.unique(np.asarray(ph).astype(str), return_inverse=True)
    n = inv.max() + 1
    S = [np.bincount(inv[k], weights=x[k], minlength=n) for k in (seen, ~seen)]
    C = [np.bincount(inv[k], minlength=n).astype(float) for k in (seen, ~seen)]
    rng, out = np.random.default_rng(0), []
    for _ in range(n_boot):
        w = boot_counts(n, rng)
        out.append((w @ S[1]) / (w @ C[1]) - (w @ S[0]) / (w @ C[0]))
    return (float(x[~seen].mean() - x[seen].mean()), *map(float, np.nanquantile(out, (.025, .975))))


def matched_gap(x, seen, ph, strata, n_boot=N_BOOT) -> dict:
    """unseen − seen with the seen images re-weighted to the unseen images' strata. Strata lacking either group drop out."""
    x, seen = np.asarray(x, float), np.asarray(seen, bool)
    _, st = np.unique(np.asarray(strata).astype(str), return_inverse=True)
    both = np.isin(st, np.intersect1d(st[seen], st[~seen]))
    kept = float(both[~seen].mean())
    x, seen, st, ph = x[both], seen[both], np.unique(st[both], return_inverse=True)[1], np.asarray(ph).astype(str)[both]
    _, inv = np.unique(ph, return_inverse=True)
    df = pd.DataFrame({"p": inv, "s": st, "u": ~seen, "x": x}).groupby(["p", "s", "u"]).x.agg(["sum", "size"]).reset_index()
    p, s, u, tot, cnt = (df[c].to_numpy() for c in ("p", "s", "u", "sum", "size"))
    ns = st.max() + 1

    def gap(w):
        a = w[p]
        xs = np.bincount(s[~u], (a * tot)[~u], ns)
        cs = np.bincount(s[~u], (a * cnt)[~u], ns)
        xu = np.bincount(s[u], (a * tot)[u], ns)
        cu = np.bincount(s[u], (a * cnt)[u], ns)
        ok = (cs > 0) & (cu > 0)
        return (xu[ok].sum() - (xs[ok] / cs[ok] * cu[ok]).sum()) / cu[ok].sum()

    n, rng = inv.max() + 1, np.random.default_rng(0)
    b = [gap(boot_counts(n, rng)) for _ in range(n_boot)]
    return {"gap": (float(gap(np.ones(n))), *map(float, np.nanquantile(b, (.025, .975)))), "unseen_kept": kept}


def ols_gap(y, unseen, ph, num: np.ndarray, cat=None, n_boot=N_BOOT) -> tuple:
    """Coefficient of `unseen` in a linear regression with numeric covariates and optional category dummies."""
    y, unseen = np.asarray(y, float), np.asarray(unseen, float)
    D = pd.get_dummies(pd.Series(cat), dtype=float).to_numpy() if cat is not None else np.ones((len(y), 1))
    X = np.c_[unseen, (num - num.mean(0)) / num.std(0), D]
    _, inv = np.unique(np.asarray(ph).astype(str), return_inverse=True)
    n, rng = inv.max() + 1, np.random.default_rng(0)

    def fit(w):
        r = np.sqrt(w)[:, None]
        return np.linalg.lstsq(X * r, y * r[:, 0], rcond=None)[0][0]

    b = [fit(boot_counts(n, rng)[inv].astype(float)) for _ in range(n_boot)]
    return (float(fit(np.ones(len(y)))), *map(float, np.quantile(b, (.025, .975))))


def ci(x, cl) -> tuple:
    return cluster_bootstrap_ci(np.asarray(x, float), np.asarray(cl), n_boot=N_BOOT)


def save(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------- OSV-5M
def osv() -> None:
    tr = train_meta()
    n_by = Counter(tr.creator_username.dropna())
    ids = np.concatenate([np.load(p, allow_pickle=True) for p in sorted(OSV.glob("ids_test_*.npy"))]).astype(str)
    te = pd.read_parquet(OSV / "meta_test.parquet").drop_duplicates("id")
    te = te.assign(id=te.id.astype(str)).set_index("id").loc[ids].reset_index()  # row order of static_s*.npz
    te["ph"] = te.creator_username.fillna("?")
    te["n_train"] = te.ph.map(n_by).fillna(0).astype(int)
    seen = (te.n_train > 0).to_numpy()
    te["km"] = nearest_km(tree(tr), te.latitude, te.longitude)
    strata = te.country.astype(str) + "|" + pd.cut(te.km, DIST_BINS, include_lowest=True).astype(str)

    cells = GeoCells.load(P1 / "cells.json")
    y = cells.assign(te.latitude.values, te.longitude.values, te.country.values, te.region.values, te["sub-region"].values)
    score, country, conf, hit, es = [], [], [], [], []
    for s in (0, 1, 2):
        z = np.load(P1 / f"static_s{s}.npz")
        i = z["idx_argmax"]
        sc = geoguessr_score(haversine_km(cells.centers[i, 0], cells.centers[i, 1], te.latitude.values, te.longitude.values))
        print(f"B1 s{s}: {sc.mean():.1f}")
        score.append(sc)
        country.append(cells.countries[i] == te.country.values)
        conf.append(z["top1p"])
        hit.append(i == y)
        j = z["idx_expected_score"]
        es.append(geoguessr_score(haversine_km(cells.centers[j, 0], cells.centers[j, 1], te.latitude.values, te.longitude.values)))
    published = json.loads((P1 / "static_results.json").read_text(encoding="utf-8"))
    for s in range(3):
        assert abs(score[s].mean() - published["seeds"][str(s)]["argmax"]["score"]) < 0.01, "B1 does not reproduce"
    b1 = {"score": np.mean(score, 0), "country": 100 * np.mean(country, 0), "conf": 100 * np.mean(conf, 0), "hit": 100 * np.mean(hit, 0)}
    b1["over"] = b1["conf"] - b1["hit"]

    d = np.load(P1 / "b0_knn.npz", allow_pickle=True)
    q, pred = d["q"], d["pred"]
    b0 = {"score": geoguessr_score(haversine_km(pred[:, 0].astype(float), pred[:, 1].astype(float),
                                                te.latitude.values[q], te.longitude.values[q])),
          "country": 100.0 * (pred[:, 2] == te.country.values[q])}
    assert abs(b0["score"].mean() - published["b0_b0subset"]["score"]) < 0.01, "B0 does not reproduce"

    ph, seq = te.ph.to_numpy(), te.sequence.to_numpy()
    out = {"n": len(te), "n_unseen": int((~seen).sum()), "ph_unseen": int(te.ph[~seen].nunique()), "ph_seen": int(te.ph[seen].nunique()),
           "km_median": {"seen": float(te.km[seen].median()), "unseen": float(te.km[~seen].median())}, "rows": {}}
    for name, vals, ix in (("B1", b1, np.arange(len(te))), ("B0", b0, q)):
        for m, x in vals.items():
            k = seen[ix]
            out["rows"][f"{name} {m}"] = {
                "all_published": ci(x, seq[ix]), "all_photographer": ci(x, ph[ix]),
                "seen": ci(x[k], ph[ix][k]), "unseen": ci(x[~k], ph[ix][~k]), "n_unseen": int((~k).sum()),
                "raw": group_gap(x, k, ph[ix]), "adj": matched_gap(x, k, ph[ix], strata.to_numpy()[ix])}
            print(name, m, out["rows"][f"{name} {m}"]["raw"], out["rows"][f"{name} {m}"]["adj"], flush=True)
    out["contrasts"] = {}
    for name, x, ix in (("B1 − B0, same 20,000 queries", b1["score"][q] - b0["score"], q),
                        ("H1: expected-score − argmax decoding", np.mean(es, 0) - b1["score"], np.arange(len(te)))):
        k = seen[ix]
        out["contrasts"][name] = {"published": ci(x, seq[ix]), "photographer": ci(x, ph[ix]), "seen": ci(x[k], ph[ix][k]),
                                  "unseen": ci(x[~k], ph[ix][~k]), "gap": group_gap(x, k, ph[ix])}
    dose = pd.cut(te.n_train, [-1, 0, 10, 100, 1000, 1e9], labels=["0", "1–10", "11–100", "101–1,000", "> 1,000"])
    out["dose"] = [{"bin": str(b), "n": int((dose == b).sum()), "photographers": int(te.ph[dose == b].nunique()),
                    "score": ci(b1["score"][dose == b], ph[dose == b]), "country": float(b1["country"][dose == b].mean()),
                    "km": float(te.km[dose == b].median())} for b in dose.cat.categories]
    save("osv", out)


# ----------------------------------------------------------------- Mapillary
def loc_table() -> pd.DataFrame:
    tr = train_meta()
    known, t = set(tr.creator_username.dropna()), tree(tr)
    man = {}
    for line in (MLY / "manifest.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        man[str(r.get("loc_id", r.get("id")))] = r
    rows = []
    for split, locs in splits().items():
        for loc in locs:
            nodes = json.loads((MLY / "graphs" / f"{loc}.json").read_text(encoding="utf-8"))["nodes"]
            c = Counter(str(n.get("creator") or "?") for n in nodes)
            ph, k = c.most_common(1)[0]
            rows.append({"loc": loc, "split": split, "ph": ph, "share": k / len(nodes), "seen": ph in known,
                         "any_seen": any(x in known for x in c), "lat": np.mean([n["lat"] for n in nodes]),
                         "lon": np.mean([n["lon"] for n in nodes]), "country": man[loc].get("country")})
    L = pd.DataFrame(rows).set_index("loc")
    assert L.country.notna().all(), "location without a country"
    L["km"] = nearest_km(t, L.lat, L.lon)
    L["dens"] = t.query_ball_point(xyz(L.lat, L.lon), 2 * np.sin(100 / R_KM / 2), return_length=True, workers=4)
    return L


def mly() -> None:
    L = loc_table()
    ev, test = splits()["eval"], splits()["test"]
    out = {"locs": {s: {"n": int(len(g)), "seen": int(g.seen.sum()), "photographers": int(g.ph.nunique())} for s, g in L.groupby("split")},
           "km_median": {str(k): float(v) for k, v in L.groupby("seen").km.median().items()},
           "dens_median": {str(k): float(v) for k, v in L.groupby("seen").dens.median().items()},
           "mixed": int((L.share < 1).sum()), "levels": {}, "contrasts": {}}
    tt = table(pd.read_csv(ROOT / "runs/phase3_followup/eval/test.csv", dtype={"loc": str}))
    old = load_baselines(None, ["never_move", "frontier_s1_k39"])

    # levels: every location, policies that never used the location splits
    pooled = pd.concat([old, tt.raw[tt.raw.policy.isin(["never_move", "frontier_s1_k39"])]])
    num = np.c_[np.log(L.km + 1), np.log(L.dens + 1)]
    for p, g in pooled.groupby("policy"):
        y = g.groupby("loc").score.mean().reindex(L.index)
        assert y.notna().all()
        out["levels"][p] = {"n": len(y), "seen": ci(y[L.seen], L.ph[L.seen]), "unseen": ci(y[~L.seen], L.ph[~L.seen]),
                            "raw": group_gap(y, L.seen, L.ph), "adj_place": ols_gap(y, ~L.seen, L.ph, num),
                            "adj": ols_gap(y, ~L.seen, L.ph, num, L.country)}
        print(p, out["levels"][p], flush=True)

    def contrast(name, d: pd.Series, want: tuple | None = None):
        loc = d.index.get_level_values("loc")
        ph, seen = L.ph.reindex(loc).to_numpy(), L.seen.reindex(loc).to_numpy()
        r = {"published": ci(d, loc), "photographer": ci(d, ph), "seen": ci(d[seen], ph[seen]), "unseen": ci(d[~seen], ph[~seen]),
             "gap": group_gap(d, seen, ph), "n_seen": int(loc[seen].nunique()), "n_unseen": int(loc[~seen].nunique())}
        if want is not None:
            assert np.allclose(np.round(r["published"]), want, atol=1), (name, r["published"], want)
        out["contrasts"][name] = r
        print(f"{name}: {f(r['published'])} | ph {f(r['photographer'])} | seen {f(r['seen'])} | unseen {f(r['unseen'])}", flush=True)

    b = pd.read_csv(BASELINES, dtype={"loc": str}, usecols=["loc", "start", "policy", "score"])
    b = b[b["loc"].isin(ev)].groupby(["policy", "loc", "start"]).score.mean()
    g = lambda p: b[p].sort_index()  # noqa: E731
    contrast("H0a: look around − never move", g("look_around") - g("never_move"), (433, 314, 552))
    contrast("H0a: frontier − look around", g("frontier_s1_k39") - g("look_around"), (284, 191, 380))
    contrast("H0a: confidence stop − look around", g("confstop_s1_t4500") - g("look_around"), (279, 183, 375))
    contrast("H0a: oracle E2 − oracle E1", g("oracle_e2") - g("oracle_e1"), (436, 339, 538))
    contrast("H0a: oracle luck (surrogate truth)", g("oracle_e2_snull") - g("oracle_e1_snull"), (288, 222, 354))

    ref, _, mix, _ = compare(tt, PRIMARY, EXTENDED_BASELINES)
    fixed = [f"frontier_s1_k{k}" for k in (*SHORT_KS, *KS)]
    _, wmix = versus_mixture(tt, PRIMARY, fixed)
    P = tt.get(PRIMARY)
    contrast("H5: policy − best rule", P - tt.get(ref), (10, -15, 34))
    contrast("H5: policy − best mix of rules", P - sum(w * tt.get(x) for x, w in mix), (2, -22, 24))
    contrast("H5: policy − mix of fixed walks", P - sum(w * tt.get(x) for x, w in wmix), (91, 55, 128))
    contrast("H5: policy − frontier k = 39", P - tt.get("frontier_s1_k39"), (-69, -116, -18))

    # opponents picked again inside each group, so steps match within the group
    out["refit"] = {}
    for lab, k in (("seen", True), ("unseen", False)):
        t2 = table(tt.raw[tt.raw["loc"].isin(L.index[L.seen == k])])
        _, m2 = versus_mixture(t2, PRIMARY, EXTENDED_BASELINES)
        d = t2.get(PRIMARY) - sum(w * t2.get(x) for x, w in m2)
        out["refit"][lab] = {"score": t2.mean(PRIMARY), "steps": t2.mean(PRIMARY, "steps"), "mix": m2,
                             "diff": ci(d, L.ph.reindex(d.index.get_level_values("loc")))}
        print(lab, out["refit"][lab], flush=True)
    # sensitivity: single-photographer locations only
    pure = L.index[L.share == 1]
    d = P - sum(w * tt.get(x) for x, w in mix)
    out["pure"] = {}
    for lab, k in (("seen", True), ("unseen", False)):
        x = d[d.index.get_level_values("loc").isin(pure.intersection(L.index[L.seen == k]))]
        out["pure"][lab] = ci(x, L.ph.reindex(x.index.get_level_values("loc")))
    save("mly", out)


def lv(t, nd: int = 0) -> str:
    return f"{t[0]:.{nd}f} [{t[1]:.{nd}f}, {t[2]:.{nd}f}]"


def report() -> None:
    o, m = (json.loads((OUT / f"{n}.json").read_text(encoding="utf-8")) for n in ("osv", "mly"))
    L = ["# Photographer split (written by `scripts/phase3/photographer_split.py report`)", "",
         "Rules: `README.md`, written first. Exploratory. \"Unseen\" = none of our 1M training images is by that photographer. "
         "95% CIs are bootstraps over photographers unless a column says otherwise.", "",
         "## OSV-5M test: B0 and B1", "",
         f"{o['n']:,} images; {o['n_unseen']:,} ({100 * o['n_unseen'] / o['n']:.1f}%) from {o['ph_unseen']} unseen photographers. "
         f"B0 uses 20,000 queries, {o['rows']['B0 score']['n_unseen']} of them unseen. Median distance to the nearest training image: "
         f"{o['km_median']['seen']:.0f} km seen, {o['km_median']['unseen']:.0f} km unseen. "
         "The adjusted gap re-weights seen images to the unseen mix of country × distance to the nearest training image.", "",
         "| Metric | All, CI over sequences (published) | All, CI over photographers | Seen | Unseen | Unseen − seen, raw | Unseen − seen, adjusted |",
         "|---|---|---|---|---|---|---|"]
    lab = {"score": "score", "country": "country %", "conf": "mean confidence %", "hit": "top-1 cell correct %", "over": "overconfidence, points"}
    for k, r in o["rows"].items():
        name, metric = k.split()
        nd = 0 if metric == "score" else 1
        L.append(f"| {name} {lab[metric]} | {lv(r['all_published'], nd)} | {lv(r['all_photographer'], nd)} | {lv(r['seen'], nd)} | "
                 f"{lv(r['unseen'], nd)} | {f(r['raw'], nd)} | {f(r['adj']['gap'], nd)} |")
    L += ["", "By how many training images the test photographer has (B1; not adjusted for place):", "",
          "| Training images by the photographer | Test images | Photographers | B1 score | Country % | Median km to nearest training image |",
          "|---|---|---|---|---|---|"]
    L += [f"| {d['bin']} | {d['n']:,} | {d['photographers']:,} | {lv(d['score'])} | {d['country']:.1f} | {d['km']:.0f} |" for d in o["dose"]]
    L += ["", "## Mapillary: score levels", "", "All 755 locations. *Place* = log distance to the nearest training image and log training images within 100 km.", "",
          "| Policy | Seen | Unseen | Unseen − seen, raw | Adjusted for place | Adjusted for place and country |", "|---|---|---|---|---|---|"]
    for k, r in m["levels"].items():
        L.append(f"| `{k}` | {lv(r['seen'])} | {lv(r['unseen'])} | {f(r['raw'])} | {f(r['adj_place'])} | {f(r['adj'])} |")
    s = m["locs"]
    L += ["", "## Contrasts", "", f"H0a: {s['eval']['n']} locations, {s['eval']['seen']} seen. H5: {s['test']['n']} locations, {s['test']['seen']} seen.", "",
          "| Contrast | Published CI | CI over photographers | Seen | Unseen | Unseen − seen |", "|---|---|---|---|---|---|"]
    for k, r in {**o["contrasts"], **m["contrasts"]}.items():
        L.append(f"| {k} | {f(r['published'])} | {f(r['photographer'])} | {f(r['seen'])} | {f(r['unseen'])} | {f(r['gap'])} |")
    L += ["", "H5 with the opponent mix picked again inside each group (so steps match within the group):", "",
          "| Group | Policy score | Steps | Policy − best mix of rules |", "|---|---|---|---|"]
    L += [f"| {k} | {r['score']:.0f} | {r['steps']:.1f} | {f(r['diff'])} |" for k, r in m["refit"].items()]
    L += ["", f"Only locations with a single photographer, published mix: seen {f(m['pure']['seen'])}, unseen {f(m['pure']['unseen'])}."]
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=("osv", "mly", "report"))
    {"osv": osv, "mly": mly, "report": report}[ap.parse_args().part]()
