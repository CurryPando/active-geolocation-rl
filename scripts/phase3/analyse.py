"""Phase 3 result tables and the Pareto plot (H4, H5, H7), from evaluate.py's CSV and the logged baselines.

    uv run python scripts/phase3/analyse.py --split val    # writes to runs/phase3/analysis_val/
    uv run python scripts/phase3/analyse.py --split eval   # writes experiments/H*/results.md + pareto.png

Statistics follow the baseline study: scores are averaged over head seeds per (location, start), and
CIs are 95% cluster bootstraps over locations. Criteria are in the experiments' READMEs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import (COSTS, EXP, H4_COST, H7_BUDGETS, PARETO_BASELINES, RUNS, SEEDS, group_name, load_baselines)

from georl.eval.metrics import cluster_bootstrap_ci
from georl.tier_s.ppo import ARMS

KEY = ["loc", "start"]


class Table:
    """Per-episode means over head seeds, for policies and baselines alike."""

    def __init__(self, runs: pd.DataFrame, baselines: pd.DataFrame):
        seeds = sorted(runs.head_seed.unique())
        self.raw = pd.concat([runs, baselines[baselines.head_seed.isin(seeds)]], ignore_index=True)
        self.n_seeds = len(seeds)
        g = self.raw.groupby(["policy", *KEY])
        self.ep = g[["score", "steps", "moves"]].mean()
        if (g.size() != self.n_seeds).any():
            bad = g.size()[g.size() != self.n_seeds].index.get_level_values(0).unique().tolist()
            sys.exit(f"these policies do not have exactly one run for each head seed {seeds}: {bad}")
        self.names = set(self.ep.index.get_level_values(0))

    def get(self, p: str, col: str = "score") -> pd.Series:
        return self.ep.loc[p, col].sort_index()

    def mean(self, p: str, col: str = "score") -> float:
        return float(self.get(p, col).mean())

    def ci(self, x: pd.Series) -> tuple[float, float, float]:
        return cluster_bootstrap_ci(x.to_numpy(), x.index.get_level_values("loc").to_numpy(), n_boot=2000)

    def diff(self, a: str, b: str, col: str = "score") -> tuple[float, float, float]:
        x = self.get(a, col) - self.get(b, col)
        if x.isna().any():
            sys.exit(f"{a} and {b} were not run on the same starts")
        return self.ci(x)


def f(t: tuple[float, float, float], nd: int = 0) -> str:
    return f"{t[0]:+.{nd}f} [{t[1]:+.{nd}f}, {t[2]:+.{nd}f}]"


def pick_reference(t: Table, steps: float, base: list[str] = PARETO_BASELINES) -> str:
    """PLAN.md §8: the highest-scoring baseline point among those using at most `steps` mean steps."""
    ok = [b for b in ["never_move", *base] if t.mean(b, "steps") <= steps + 1e-9]
    return max(ok, key=t.mean)


def mixture(points: list[tuple[str, float, float]], steps: float) -> list[tuple[str, float]]:
    """Best score reachable at exactly ≤ `steps` by randomising between two baselines: [(name, weight), ...]."""
    ok = [p for p in points if p[1] <= steps + 1e-9]
    best = max(ok, key=lambda p: p[2])
    val, mix = best[2], [(best[0], 1.0)]
    for a in ok:
        for b in points:
            if b[1] > steps:
                w = (steps - a[1]) / (b[1] - a[1])
                v = (1 - w) * a[2] + w * b[2]
                if v > val + 1e-9:
                    val, mix = v, [(a[0], 1 - w), (b[0], w)]
    return mix


def versus_mixture(t: Table, p: str, base: list[str] = PARETO_BASELINES) -> tuple[tuple[float, float, float], list[tuple[str, float]]]:
    pts = [(b, t.mean(b, "steps"), t.mean(b)) for b in ["never_move", *base]]
    mix = mixture(pts, t.mean(p, "steps"))
    return t.ci(t.get(p) - sum(w * t.get(b) for b, w in mix)), mix


def h5_policies(recipe: str) -> list[tuple[float, str]]:
    return [(c, group_name(recipe, c)) for c in COSTS]


def header(title: str, t: Table, split: str) -> list[str]:
    idx = t.get("never_move").index
    L = [f"# {title} (written by `scripts/phase3/analyse.py`)", "",
         f"Split: **{split}**, {idx.get_level_values('loc').nunique()} locations, {len(idx)} starts, "
         f"{t.n_seeds} head seed(s), one PPO run per head seed. Greedy policies, argmax decoder, forced commit. "
         "95% cluster-bootstrap CIs over locations, scores averaged over seeds first.", ""]
    if split != "eval" or t.n_seeds < len(SEEDS):
        L += ["> **Not a result.** Tuning split or too few seeds; for checking the pipeline only.", ""]
    return L


# ------------------------------------------------------------------- H4
def h4(t: Table, out: Path, split: str) -> list[str]:
    L = header("H4 results: credit assignment", t, split)
    names = {a: group_name(a, H4_COST) for a in ARMS}
    names = {a: n for a, n in names.items() if n in t.names}
    if "terminal" not in names:
        return []
    obj = lambda n: t.get(n) - H4_COST * t.get(n, "steps")  # noqa: E731
    base = obj(names["terminal"])
    L += [f"Objective = score − {H4_COST} × steps, which is what every arm optimises.", "",
          "| Arm | Score | Steps | Objective | Objective − terminal | Score − terminal |", "|---|---|---|---|---|---|"]
    for a, n in names.items():
        o = obj(n)
        d = ("—", "—") if a == "terminal" else (f(t.ci(o - base)), f(t.diff(n, names["terminal"])))
        L.append(f"| {a} | {t.mean(n):.0f} | {t.mean(n, 'steps'):.1f} | {o.mean():.0f} | {d[0]} | {d[1]} |")

    seeds = sorted(t.raw[t.raw.policy == names["terminal"]].head_seed.unique())
    logs = {(a, s): pd.read_csv(out / "train" / f"{n}_s{s}" / "log.csv") for a, n in names.items() for s in seeds}
    smooth = lambda d: d.val_objective.rolling(3, min_periods=1).mean()  # noqa: E731
    L += ["", "## Sample efficiency (val locations, 3-point moving average)", "",
          "Env steps, including branch rollouts, until the arm first reaches the terminal arm's *final* val objective "
          "for the same head seed. The learning curves are noisy (40 locations), so read this with the table above.", "",
          "| Arm | " + " | ".join(f"seed {s}" for s in seeds) + " | Mean objective over training |",
          "|---|" + "---|" * (len(seeds) + 1)]
    for a in names:
        cells, auc = [], []
        for s in seeds:
            d, goal = logs[(a, s)], smooth(logs[("terminal", s)]).iloc[-1]
            hit = d.env_steps[smooth(d) >= goal]
            cells.append(f"{hit.iloc[0] / 1e6:.2f}M" if len(hit) else "never")
            auc.append(np.interp(np.linspace(0, d.env_steps.iloc[-1], 200), d.env_steps, d.val_objective).mean())
        L.append(f"| {a} | " + " | ".join(cells) + f" | {np.mean(auc):.0f} |")
    return L


# ------------------------------------------------------------------- H5
def h5(t: Table, out: Path, split: str, sel: dict) -> list[str]:
    pols = [(c, n) for c, n in h5_policies(sel["recipe"]) if n in t.names]
    if not pols:
        return []
    primary = sel.get("primary_cost")
    L = header("H5 results: learning when to move", t, split)
    L += [f"Recipe (picked on val from H4): **{sel['recipe']}**. Primary cost (picked on val): **{primary}** points per step. "
          "The other costs are secondary: five looks at one test, uncorrected.", "",
          "Reference = best baseline using ≤ the policy's mean steps (the PLAN.md §8 test). Matched mixture = best "
          "randomised mix of two baselines at the *same* mean steps. The baseline grid is coarse, so the reference may use "
          "several fewer steps than the policy, which flatters the policy; the mixture removes that.", "",
          "| Cost | Score | Steps | Moves | Reference (steps) | Policy − reference | Policy − matched mixture | − frontier k = 39 | − look around |",
          "|---|---|---|---|---|---|---|---|---|"]
    verdict = ""
    for c, n in pols:
        ref = pick_reference(t, t.mean(n, "steps"))
        d, (m, _) = t.diff(n, ref), versus_mixture(t, n)
        star = "**" if c == primary else ""
        L.append(f"| {star}{c:g}{star} | {t.mean(n):.0f} | {t.mean(n, 'steps'):.1f} | {t.mean(n, 'moves'):.1f} | "
                 f"{ref} ({t.mean(ref, 'steps'):.1f}) | {f(d)} | {f(m)} | {f(t.diff(n, 'frontier_s1_k39'))} | "
                 f"{f(t.diff(n, 'look_around'))} |")
        if c == primary:
            # "the cheapest baseline point it matches": fewest steps among baselines scoring at least as well
            dearer = [b for b in PARETO_BASELINES if t.mean(b) >= t.mean(n)]
            match = min(dearer, key=lambda b: t.mean(b, "steps")) if dearer else None
            sd = t.diff(n, match, "steps") if match else None
            if d[1] > 0:
                verdict = f"**Pass** on score: {f(d)} vs {ref}."
                if m[1] <= 0:
                    verdict += f" But not against the matched mixture ({f(m)}): the gain may only be the step grid. Report as fragile."
            elif d[2] < 0:
                verdict = f"**Fail**: significantly below {ref} ({f(d)})."
            elif sd and sd[2] < 0:
                verdict = (f"**Steps-only win, literal PLAN rule** (does not pass H5): score CI vs {ref} includes 0 ({f(d)}), and "
                           f"{match}, the cheapest baseline scoring at least as well, takes more steps ({f(sd, 1)}). "
                           "This rule fires whenever the policy's point estimate tops the reference, so only believe it if "
                           f"the matched-mixture CI is also above 0: {f(m)}, {'it is' if m[1] > 0 else 'it is NOT'}.")
            else:
                verdict = f"**No win** on score or steps: {f(d)} vs {ref}."
    L += ["", "## Verdict (primary cost)", "", verdict or "No primary cost selected yet (`run_suite.py` does it)."]

    L += ["", "## Headings of the views taken", "",
          "Share of distinct views along a road (0°) and facing the roadside (90°), from graph edge bearings. A gain that "
          "comes with a higher road-axis share than the frontier explorer's may only be the Phase 2 heading effect.", "",
          "| Policy | Road axis | Roadside | Distinct views |", "|---|---|---|---|"]
    for lab, n in [("Frontier, scan 1, k = 39", "ref_frontier_s1_k39"),
                   ("Frontier, side-facing, k = 39", "ref_frontier_side_s1_k39")] + [(f"PPO, cost {c:g}", n) for c, n in pols]:
        r = t.raw[t.raw.policy == n]
        L.append(f"| {lab} | {r.axis_views.sum() / r.views.sum():.0%} | {r.side_views.sum() / r.views.sum():.0%} | {r.views.mean():.1f} |")
    if split == "eval":
        L += ["", "For scale only (Phase 2, same half): pooling every road-axis view scores 3157; oracle E2 scores 3669 and is "
              "a loose, mostly-luck ceiling, not a gap to close."]
    L += ["", "![Score against steps](pareto.png)"]
    return L


def pareto_plot(t: Table, sel: dict, dest: Path, split: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid = "#191919", "#666666", "#e4e4e4"
    fig, ax = plt.subplots(figsize=(8, 5), dpi=160)
    pols = [(c, n) for c, n in h5_policies(sel["recipe"]) if n in t.names]
    fams = [("Frontier explorer, fixed budget", [f"frontier_s1_k{k}" for k in (8, 16, 24, 32, 39)], "#257de0", "s"),
            ("Confidence stop", [b for b in PARETO_BASELINES if b.startswith("confstop")], "#f47230", "^"),
            ("PPO, by step cost", [n for _, n in pols], "#00b894", "o")]
    for lab, names, col, mk in fams:
        pts = sorted((t.mean(n, "steps"), t.mean(n)) for n in names)
        ax.plot(*zip(*pts), color=col, lw=2, marker=mk, ms=8, mec="white", mew=1.5, label=lab,
                zorder=4 if lab.startswith("PPO") else 3)
    for c, n in pols:
        ax.annotate(f"{c:g} pts", (t.mean(n, "steps"), t.mean(n)), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8, color=ink, zorder=5)
    for n, lab in (("never_move", "Never move"), ("look_around", "Look around")):
        ax.plot(t.mean(n, "steps"), t.mean(n), "D", ms=8, color=soft, mec="white", mew=1.5, zorder=3)
        ax.annotate(lab, (t.mean(n, "steps"), t.mean(n)), xytext=(9, -4), textcoords="offset points", fontsize=8, color=ink)
    ax.set_xlabel("Mean steps per episode", color=soft)
    ax.set_ylabel("Mean GeoGuessr score", color=soft)
    note = "" if split == "eval" and t.n_seeds == len(SEEDS) else f" ({split} split, {t.n_seeds} seed(s): not a result)"
    ax.set_title("Score against steps used" + note, loc="left", color=ink, fontsize=11)
    ax.grid(color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=soft, length=0)
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, loc="lower right", labelcolor=ink, fontsize=9)
    fig.tight_layout()
    fig.savefig(dest)
    plt.close(fig)


# ------------------------------------------------------------------- H7
def h7(t: Table, out: Path, split: str, sel: dict) -> list[str]:
    name = lambda m, b: group_name(sel["recipe"], 0, b, m)  # noqa: E731
    bs = [b for b in H7_BUDGETS if name("belief", b) in t.names and name("stack", b) in t.names]
    if not bs:
        return []
    L = header("H7 results: belief memory vs stacked views", t, split)
    L += [f"Recipe {sel['recipe']}, step cost 0, one policy trained per budget. Both arms commit with the same belief "
          "decoder D; only what the policy sees differs.", "",
          "| Budget | Belief: score (steps) | Stack: score (steps) | Belief − stack |", "|---|---|---|---|"]
    for b in bs:
        x, y = name("belief", b), name("stack", b)
        L.append(f"| {b} | {t.mean(x):.0f} ({t.mean(x, 'steps'):.1f}) | {t.mean(y):.0f} ({t.mean(y, 'steps'):.1f}) | {f(t.diff(x, y))} |")
    lo, hi = bs[0], bs[-1]
    gap = lambda b: t.get(name("belief", b)) - t.get(name("stack", b))  # noqa: E731
    d = t.ci(gap(hi) - gap(lo))
    v = ("**Supported**: the stacked-view policy degrades more with horizon." if d[1] > 0 else
         "**Reversed**: the belief policy degrades more with horizon." if d[2] < 0 else
         "**No detectable difference**: memory is not shown to be the bottleneck.")
    L += ["", f"Growth of the gap from budget {lo} to {hi}: {f(d)}. {v}"]
    return L


def load_table(out: Path, split: str) -> Table:
    path = out / "eval" / f"{split}.csv"
    if not path.exists():
        sys.exit(f"{path} missing; run evaluate.py --split {split}")
    return Table(pd.read_csv(path, dtype={"loc": str}),
                 load_baselines(split, ["never_move", "look_around", *PARETO_BASELINES]))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("val", "eval"), default="val")
    ap.add_argument("--out", type=Path, default=RUNS)
    args = ap.parse_args()
    t = load_table(args.out, args.split)
    sel = json.loads((args.out / "selection.json").read_text(encoding="utf-8"))
    official = args.split == "eval" and args.out.resolve() == RUNS.resolve()
    for exp, lines in (("H4_shaping", h4(t, args.out, args.split)), ("H5_when_to_move", h5(t, args.out, args.split, sel)),
                       ("H7_memory", h7(t, args.out, args.split, sel))):
        if not lines:
            print(f"{exp}: no finished runs, skipped")
            continue
        dest = EXP / exp if official else args.out / f"analysis_{args.split}" / exp
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        if exp.startswith("H5"):
            pareto_plot(t, sel, dest / "pareto.png", args.split)
        print("\n".join(lines), f"\n-> {dest}\n")


if __name__ == "__main__":
    main()
