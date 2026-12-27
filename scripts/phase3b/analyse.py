"""Phase 3b: score the Kaggle answers and apply the H3 / H6 rules.

    uv run python scripts/phase3b/analyse.py --dev   # prompt check on validation locations -> runs/phase3b/dev.md
    uv run python scripts/phase3b/analyse.py         # results.md in experiments/{H3_belief_text,H6_hypotheses}/

Reads every <model>/gen_*.jsonl under runs/phase3b/out/ (the notebook's output) and runs/phase3b/jobs_meta.csv.
Answers to prompts that are no longer in the bundle are ignored.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from georl.eval.metrics import cluster_bootstrap_ci
from georl.geo import geodesic_km, haversine_km
from georl.rewards.score import geoguessr_score
from georl.vlm.probe import parse_guess
from georl.vlm.runner import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
RUNS, EXP = ROOT / "runs" / "phase3b", ROOT / "experiments"
PRIMARY = "Qwen3.5-4B"
HEADS, RIGHT_KM, N_BOOT = (0, 1, 2), 750.0, 4000
H3_ARMS, H6_ARMS = ("image", "belief", "swap", "text"), ("top1", "list", "hyp")


def km_to(df: pd.DataFrame, a: str, b: str) -> np.ndarray:
    return np.array([geodesic_km(p[:2], p[2:]) for p in
                     df[[f"{a}_lat", f"{a}_lon", f"{b}_lat", f"{b}_lon"]].to_numpy(float)])


def load(files: list[Path], meta: pd.DataFrame) -> pd.DataFrame:
    """One row per answered job, with the parsed guess (NaN if there is none)."""
    gen = pd.DataFrame([r for p in files for r in read_jsonl(p)])
    gen = gen.drop_duplicates("id")[["id", "text", "n_new", "capped", "sec"]]
    df = meta.merge(gen, on="id", validate="one_to_one")
    g = [parse_guess(t) or (np.nan, np.nan) for t in df.text]
    df["guess_lat"], df["guess_lon"] = np.array(g, float).reshape(-1, 2).T
    df["parsed"] = df.guess_lat.notna()
    return df


def scored(df: pd.DataFrame, fallback: str) -> pd.DataFrame:
    """Add km, score (forced commit: `fallback` point if unparsed) and raw score (0 if unparsed)."""
    df = df.copy()
    for c in ("lat", "lon"):
        df[f"final_{c}"] = df[f"guess_{c}"].fillna(df[f"{fallback}_{c}"])
    df["km"] = km_to(df, "final", "true")
    df["score"] = geoguessr_score(df.km.to_numpy())
    df["raw"] = df.score.where(df.parsed, 0.0)
    return df


def ci(values, clusters, scale=1.0, digits=0) -> tuple[float, float, str]:
    """(low, high, 'mean [low, high]')"""
    m, lo, hi = (scale * x for x in cluster_bootstrap_ci(values, clusters, n_boot=N_BOOT))
    return lo, hi, f"{m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


# ------------------------------------------------------------------ H3
def h3(df: pd.DataFrame) -> tuple[list[str], str]:
    df = df[df.kind == "h3"]
    # the image arm has no belief text: repeat it for every head, so its fallback is each head's decoder
    dec = df[df.arm == "belief"].drop_duplicates(["loc", "start", "head"])[["loc", "start", "head", "dec_lat", "dec_lon"]]
    img = df[df.arm == "image"].drop(columns=["head", "dec_lat", "dec_lon"]).merge(dec, on=["loc", "start"])
    df = scored(pd.concat([df[df.arm != "image"], img], ignore_index=True), "dec")
    n_arms = df.groupby(["loc", "start"]).id.transform("size")
    dropped = df[n_arms < len(HEADS) * len(H3_ARMS)].groupby(["loc", "start"]).ngroups
    df = df[n_arms == len(HEADS) * len(H3_ARMS)]
    if df.empty:
        return ["No complete H3 episode."], "no data"
    ref = df[df.arm == "belief"].copy()
    ref["score"] = geoguessr_score(km_to(ref, "dec", "true"))
    wide = df.pivot_table(index=["loc", "start"], columns="arm", values="score")
    wide["decoder"] = ref.groupby(["loc", "start"]).score.mean()
    locs = wide.index.get_level_values(0)
    out = [f"{len(wide)} episodes at {locs.nunique()} locations, 3 belief seeds"
           + (f"; {dropped} incomplete episodes left out." if dropped else "."), "",
           "| Arm | Score | Raw | Median km | Within 750 km | Parsed |", "|---|---|---|---|---|---|"]
    for a in H3_ARMS:
        d = df[df.arm == a]
        out.append(f"| `{a}` | {d.score.mean():.0f} | {d.raw.mean():.0f} | {d.km.median():.0f} | "
                   f"{(d.km <= RIGHT_KM).mean():.1%} | {d.parsed.mean():.1%} |")
    ref_km = km_to(ref, "dec", "true")
    out.append(f"| decoder, no VLM | {ref.score.mean():.0f} | {ref.score.mean():.0f} | {np.median(ref_km):.0f} | "
               f"{(ref_km <= RIGHT_KM).mean():.1%} | — |")
    out += ["", "| Contrast | Points | Role |", "|---|---|---|"]
    low = {}
    for a, b, role in (("belief", "image", "rule 1"), ("belief", "swap", "rule 1"), ("belief", "decoder", "rule 2"),
                       ("belief", "text", "secondary"), ("image", "decoder", "secondary")):
        lo, _, s = ci(wide[a] - wide[b], locs)
        low[a, b] = lo
        out.append(f"| {a} − {b} | {s} | {role} |")
    for arm, what in (("swap", "swapped-in"), ("belief", "shown")):
        d = df[(df.arm == arm) & df.parsed]
        near = haversine_km(d.guess_lat, d.guess_lon, d.ref_lat, d.ref_lon) <= RIGHT_KM
        out.append(f"\nShare of `{arm}` guesses within 750 km of the {what} belief's first point: {near.mean():.1%}.")
    uses = low["belief", "image"] > 0 and low["belief", "swap"] > 0
    verdict = ("dead" if not uses else "promising" if low["belief", "decoder"] > 0
               else "promising (narrow): uses the belief, no better than committing to it")
    return out, verdict


# ------------------------------------------------------------------ H6
def h6(df: pd.DataFrame) -> tuple[list[str], str]:
    df = scored(df[df.kind == "h6"], "ref")
    key = ["group", "loc", "start", "head"]
    n_arms = df.groupby(key).id.transform("size")
    dropped = df[n_arms < len(H6_ARMS)].groupby(key).ngroups
    df = df[n_arms == len(H6_ARMS)].assign(right=lambda d: (d.km <= RIGHT_KM).astype(float))
    if set(df.group) != {"deceptive", "right"}:
        return ["Not enough complete H6 episodes."], "no data"
    out, res = [f"{dropped} incomplete cases left out.", ""] if dropped else [], {}
    for group, title in (("deceptive", "Deceptive starts (first guess confident and wrong)"),
                         ("right", "Confident-right starts (harm check)")):
        d = df[df.group == group]
        ref = d[d.arm == "list"]
        k4 = km_to(ref, "dec4", "true")
        out += [f"### {title}", "", f"{len(ref)} cases (start × belief seed) at {ref['loc'].nunique()} locations.", "",
                "| Arm | Right at the end | Score | Raw | Parsed | Tokens |", "|---|---|---|---|---|---|"]
        for a in H6_ARMS:
            x = d[d.arm == a]
            out.append(f"| `{a}` | {x.right.mean():.1%} | {x.score.mean():.0f} | {x.raw.mean():.0f} | "
                       f"{x.parsed.mean():.1%} | {x.n_new.mean():.0f} |")
        out.append(f"| 4-view decoder, no VLM | {(k4 <= RIGHT_KM).mean():.1%} | {geoguessr_score(k4).mean():.0f} | "
                   f"{geoguessr_score(k4).mean():.0f} | — | — |")
        out += ["", "| Contrast | Right at the end (pp) | Points |", "|---|---|---|"]
        r, s = (d.pivot(index=key[1:], columns="arm", values=v) for v in ("right", "score"))
        locs = r.index.get_level_values(0)
        for a, b in (("hyp", "list"), ("list", "top1"), ("hyp", "top1")):
            cr, cs = ci(r[a] - r[b], locs, 100, 1), ci(s[a] - s[b], locs)
            res[group, a, b] = cr, cs
            out.append(f"| {a} − {b} | {cr[2]} | {cs[2]} |")
        out.append("")
    gain = res["deceptive", "hyp", "list"][0][0] > 0
    harm = res["right", "hyp", "list"][1][1] < 0
    verdict = "dead as a prompt" if not gain else "inconclusive: recovers more, but harms right starts" if harm else "promising"
    return out, verdict


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", action="store_true", help="prompt check on the dev block only; no verdicts")
    a = ap.parse_args()
    meta = pd.read_csv(RUNS / "jobs_meta.csv", dtype={"loc": str, "block": str})
    meta = meta[(meta.block == "dev") == a.dev]
    models: dict[str, list[Path]] = {}
    for p in sorted((RUNS / "out").rglob("gen_*.jsonl")):
        models.setdefault(p.parent.name, []).append(p)
    if not models:
        sys.exit(f"no gen_*.jsonl under {RUNS / 'out'}; download the notebook's output there first")
    docs = {"H3": ["# H3 results: does a VLM use the belief summary?", ""],
            "H6": ["# H6 results: do competing hypotheses improve recovery?", ""]}
    for model in sorted(models, key=lambda m: m != PRIMARY):
        df = load(models[model], meta)
        if df.empty:
            continue
        role = "primary" if model == PRIMARY else "secondary"
        n_want = int(meta.block.isin(df.block.unique()).sum())  # the secondary model runs fewer blocks
        note = f"{len(df)} of {n_want} jobs answered; {df.capped.mean():.1%} hit the token limit."
        for h, fn in (("H3", h3), ("H6", h6)):
            body, verdict = fn(df)
            print(f"{model} {h}: {'dev block, no verdict' if a.dev else verdict}")
            docs[h] += [f"## {model} ({role})", "", note, ""]
            docs[h] += [] if a.dev else [f"**By the rule: {verdict}.**", ""]
            docs[h] += body + [""]
        if a.dev:
            bad = df[~df.parsed]
            docs["H6"] += ["### Sample answers", ""]
            for _, r in pd.concat([bad.head(5), df.groupby(["kind", "arm"]).head(1)]).iterrows():
                docs["H6"] += [f"`{r.id}` (parsed: {r.parsed})", "", "```", r.text, "```", ""]
    if a.dev:
        out = RUNS / "dev.md"
        out.write_text("\n".join(docs["H3"] + docs["H6"]), encoding="utf-8")
        print(f"wrote {out}")
        return
    for h, name in (("H3", "H3_belief_text"), ("H6", "H6_hypotheses")):
        (EXP / name / "results.md").write_text("\n".join(docs[h]).rstrip() + "\n", encoding="utf-8")
        print(f"wrote {EXP / name / 'results.md'}")


if __name__ == "__main__":
    main()
