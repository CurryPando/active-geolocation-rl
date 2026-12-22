"""Post-hoc robustness of the H5 primary contrast (not part of the verdict). Trains and selects nothing.

    uv run python scripts/phase3/robustness.py    # writes experiments/H5_when_to_move/results_robustness.md
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from analyse import f, load_table, pick_reference, versus_mixture
from common import EXP, RUNS, SEEDS, baseline_starts, group_name, load_data, splits

from georl.tier_s.sim import Sim, frontier_policy


def short_budgets(t, p: str) -> list[str]:
    """The pre-registered fixed budgets start at k = 8, above the primary policy's mean steps. Fill the gap."""
    ks, frames = (2, 3, 4, 5, 6), []
    for seed in SEEDS:
        data = load_data(seed)
        tab, node, h = baseline_starts(data, splits()["eval"])
        sim = Sim(data)
        for k in ks:
            r = sim.run_episodes(frontier_policy(sim, k), node, h)
            frames.append(tab.assign(k=k, score=sim.exact_scores(node, r["cell"])[1], steps=r["steps"]))
    x = pd.concat(frames).groupby(["k", "loc", "start"])[["score", "steps"]].mean()
    n = t.mean(p, "steps")
    L = ["", "## Short fixed budgets (post hoc)", "",
         f"Scan-1 frontier explorer at budgets the pre-registered grid leaves out. The policy uses {n:.1f} mean steps.", "",
         "| Fixed budget k | Score | Steps | Policy − fixed |", "|---|---|---|---|"]
    for k in ks:
        y = x.loc[k].sort_index()
        L.append(f"| {k} | {y.score.mean():.0f} | {y.steps.mean():.1f} | {f(t.ci(t.get(p) - y.score))} |")
    lo = int(n)
    w = n - lo
    y = (1 - w) * x.loc[lo].score.sort_index() + w * x.loc[lo + 1].score.sort_index()
    L.append(f"| mix of {lo} and {lo + 1} at the policy's steps | {y.mean():.0f} | {n:.1f} | {f(t.ci(t.get(p) - y))} |")
    return L


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t = load_table(RUNS, "eval")
    sel = json.loads((RUNS / "selection.json").read_text(encoding="utf-8"))
    p = group_name(sel["recipe"], sel["primary_cost"])
    ref, (_, mix) = pick_reference(t, t.mean(p, "steps")), versus_mixture(t, p)
    raw = t.raw.set_index(["policy", "head_seed", "loc", "start"]).score.sort_index()
    junction = t.raw.drop_duplicates(["loc", "start"]).set_index(["loc", "start"]).junction.astype(bool)
    L = ["# H5 primary contrast: robustness (post hoc, written by `scripts/phase3/robustness.py`)", "",
         f"Policy `{p}`; reference `{ref}`; matched mixture = " + " + ".join(f"{w:.2f} × `{b}`" for b, w in mix)
         + ". 95% cluster-bootstrap CIs over locations.", "",
         "| Subset | Policy − reference | Policy − matched mixture |", "|---|---|---|"]
    d1 = t.get(p) - t.get(ref)
    d2 = t.get(p) - sum(w * t.get(b) for b, w in mix)
    L.append(f"| All | {f(t.ci(d1))} | {f(t.ci(d2))} |")
    for s in sorted(t.raw.head_seed.unique()):
        a, b = raw[p, s].sort_index(), raw[ref, s].sort_index()
        m = sum(w * raw[n, s].sort_index() for n, w in mix)
        L.append(f"| Head seed {s} | {f(t.ci(a - b))} | {f(t.ci(a - m))} |")
    j = junction.reindex(d1.index)
    for lab, k in (("Single-road", ~j), ("Junction", j)):
        L.append(f"| {lab} | {f(t.ci(d1[k]))} | {f(t.ci(d2[k]))} |")
    for n in (3, 5, 10):
        top = d1.groupby("loc").mean().nlargest(n).index
        k = ~d1.index.get_level_values("loc").isin(top)
        L.append(f"| Without the {n} locations that favour the policy most | {f(t.ci(d1[k]))} | {f(t.ci(d2[k]))} |")
    g = d1.groupby("loc").mean()
    L += ["", f"Locations where the policy is better / equal / worse than the reference: {(g > 1).sum()} / "
          f"{(g.abs() <= 1).sum()} / {(g < -1).sum()}. Dropping only favourable locations is deliberately one-sided.", "",
          "| | Mean steps | p10 / p50 / p90 steps |", "|---|---|---|"]
    for n in (p, ref):
        st = t.raw[t.raw.policy == n].steps
        L.append(f"| `{n}` | {st.mean():.1f} | " + " / ".join(f"{q:.0f}" for q in np.quantile(st, (.1, .5, .9))) + " |")
    L += short_budgets(t, p)
    (EXP / "H5_when_to_move" / "results_robustness.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
