"""Phase 3b, chosen after seeing the results (so descriptive, not a test): writes experiments/H6_hypotheses/posthoc.md.

    uv run python scripts/phase3b/posthoc.py

1. H3: does the VLM beat copying line 1 of the belief text?
2. H6: how often does each prompt leave the first guess, and what is the net effect when confident-right and
   confident-wrong starts are weighted by how often they really occur?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from analyse import EXP, H6_ARMS, RIGHT_KM, RUNS, km_to, load, scored
from build_bundle import CONF_MIN

from georl.rewards.score import geoguessr_score

CASE = ["group", "loc", "start", "head"]


def weighted_ci(values, weights, clusters, n_boot=4000, seed=0) -> str:
    g = pd.DataFrame({"vw": np.asarray(values) * weights, "w": weights, "c": np.asarray(clusters)}).groupby("c").sum().to_numpy()
    b = g[np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))].sum(1)
    lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
    m = g[:, 0].sum() / g[:, 1].sum()
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main() -> None:
    meta = pd.read_csv(RUNS / "jobs_meta.csv", dtype={"loc": str, "block": str})
    meta = meta[meta.block != "dev"]
    out = ["# Phase 3b follow-up analysis (chosen after seeing the results)", "",
           "Written by `scripts/phase3b/posthoc.py`. Descriptive only: none of this changes a verdict.", ""]
    for model in ("Qwen3.5-4B", "Qwen3.5-9B"):
        df = load(sorted((RUNS / "out").rglob(f"{model}/gen_*.jsonl")), meta)
        b = scored(df[(df.kind == "h3") & (df.arm == "belief")], "dec")
        line1_km = km_to(b, "ref", "true")
        line1, one = geoguessr_score(line1_km), np.ones(len(b))
        dec = geoguessr_score(km_to(b, "dec", "true"))
        out += [f"## {model}", "", "**H3: against copying line 1 of the belief text** (points)", "",
                f"- `belief` − line 1: {weighted_ci(b.score - line1, one, b['loc'])}",
                f"- line 1 − decoder: {weighted_ci(line1 - dec, one, b['loc'])}", ""]

        sure = b.conf.to_numpy() >= CONF_MIN
        n_right, n_wrong = int((sure & (line1_km <= RIGHT_KM)).sum()), int((sure & (line1_km > RIGHT_KM)).sum())
        x = scored(df[df.kind == "h6"], "ref")
        x["moved"] = km_to(x, "final", "ref") > RIGHT_KM
        q = x[x.arm == "list"].set_index(CASE)
        score = x.pivot(index=CASE, columns="arm", values="score")
        right = x.assign(r=100.0 * (x.km <= RIGHT_KM)).pivot(index=CASE, columns="arm", values="r")
        for name, col in (("first guess", "ref"), ("4-view decoder", "dec4")):
            km = pd.Series(km_to(q, col, "true"), index=q.index)  # indexed, so it aligns with the pivots by case
            score[name] = pd.Series(geoguessr_score(km.to_numpy()), index=km.index)
            right[name] = 100.0 * (km <= RIGHT_KM)
        group = score.index.get_level_values("group")
        n = group.value_counts()
        w = np.where(group == "right", n_right / n["right"], n_wrong / n["deceptive"])
        locs = score.index.get_level_values("loc")

        moved = x.groupby(["group", "arm"]).moved.mean()
        out += ["**H6: how often the answer leaves the first guess by more than 750 km**", "",
                "| Prompt | First guess wrong | First guess right |", "|---|---|---|"]
        out += [f"| `{a}` | {moved['deceptive', a]:.1%} | {moved['right', a]:.1%} |" for a in H6_ARMS]
        out += ["", f"**H6: net effect over all confident starts** ({n_right} right, {n_wrong} wrong)", "",
                "| | Right at the end | Score |", "|---|---|---|"]
        out += [f"| {c} | {np.average(right[c], weights=w):.1f}% | {np.average(score[c], weights=w):.0f} |" for c in score]
        out += ["", "| Contrast | Right at the end (pp) | Points |", "|---|---|---|"]
        for a, c in (("hyp", "list"), ("list", "first guess"), ("list", "4-view decoder"), ("hyp", "4-view decoder")):
            out.append(f"| {a} − {c} | {weighted_ci(right[a] - right[c], w, locs)} | {weighted_ci(score[a] - score[c], w, locs)} |")
        out.append("")
    path = EXP / "H6_hypotheses" / "posthoc.md"
    path.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
