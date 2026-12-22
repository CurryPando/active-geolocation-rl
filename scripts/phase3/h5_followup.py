"""H5 follow-up: is learned stopping better than a short fixed walk? Rule: experiments/H5_followup/README.md

    uv run python scripts/phase3/h5_followup.py plan    # old data: short baselines on val, spread and sample size
    uv run python scripts/phase3/h5_followup.py train   # retrain 5 costs x 3 seeds on train + used eval half; pick cost on val
    uv run python scripts/phase3/h5_followup.py test    # score the frozen `test` split, ONCE
    uv run python scripts/phase3/h5_followup.py report  # tables from the scored CSV; can be repeated

`plan` and `train` never read the test split. `test` refuses to run twice and is logged to
runs/phase3_followup/eval_ledger.jsonl. Baselines run in the simulator, which check_sim.py holds to
the real environment on the original locations.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from analyse import Table, f, pick_reference, versus_mixture
from common import (COSTS, EXP, EXTENDED_BASELINES, KS, PARETO_BASELINES, RUNS, SEEDS, SHORT_KS, baseline_policy,
                    baseline_starts, group_name, load_baselines, load_data, load_run, splits)

from georl.tier_s.policy import greedy
from georl.tier_s.sim import Sim

OUT = RUNS.with_name("phase3_followup")
DEST = EXP / "H5_followup"
PRIMARY = "branch_c20_b40_belief"  # the policy that passed H5, unchanged (runs/phase3/train)
NEW = "re_"                        # prefix of the retrained policies in the test CSV
SIGNAL = "terminal"                # training signal of the retrained policies
FIXED = ["never_move"] + [f"frontier_s1_k{k}" for k in (*SHORT_KS, *KS)]
Z = 2.8                            # 80% power, two-sided 5%


# ----------------------------------------------------------------- evaluation
def play(data, loc_ids: list[str], seed: int, runs: dict[str, Path], baselines: list[str]) -> pd.DataFrame:
    """One row per (policy, start) for one head seed."""
    tab, node, h = baseline_starts(data, loc_ids)
    sim = Sim(data)
    jobs = [(b, sim, baseline_policy(sim, b)) for b in baselines]
    for name, path in runs.items():
        _, net, s = load_run(path, data)
        jobs.append((name, s, greedy(net)))
    frames = []
    for name, s, act in jobs:
        r = s.run_episodes(act, node, h)
        km, score = s.exact_scores(node, r["cell"])
        frames.append(tab.assign(policy=name, head_seed=seed, score=score, distance_km=km,
                                 **{k: r[k] for k in ("steps", "moves", "views", "axis_views", "side_views")}))
    return pd.concat(frames, ignore_index=True)


def run_paths(seed: int) -> dict[str, Path]:
    """The five H5 policies unchanged, and the five retrained ones."""
    old = {group_name("branch", c): RUNS / "train" / f"{group_name('branch', c)}_s{seed}" for c in COSTS}
    new = {NEW + group_name(SIGNAL, c): OUT / "train" / f"{group_name(SIGNAL, c)}_s{seed}" for c in COSTS}
    return old | new


def table(df: pd.DataFrame) -> Table:
    return Table(df, df.iloc[:0])


def tag(names: str | list[tuple[str, float]]) -> str:
    return f"`{names}`" if isinstance(names, str) else " + ".join(f"{w:.2f} × `{b}`" for b, w in names)


def compare(t: Table, p: str, base: list[str]) -> tuple:
    """(reference, policy − reference, mixture, policy − mixture)."""
    ref = pick_reference(t, t.mean(p, "steps"), base)
    m, mix = versus_mixture(t, p, base)
    return ref, t.diff(p, ref), mix, m


def old_table(split: str) -> Table:
    runs = pd.read_csv(RUNS / "eval" / f"{split}.csv", dtype={"loc": str})
    return Table(runs[runs.policy.str.fullmatch(r"branch_c\d+_b40_belief")],
                 load_baselines(split, ["never_move", *EXTENDED_BASELINES]))


# ----------------------------------------------------------------------- plan
def plan() -> None:
    L = ["# H5 follow-up: planning numbers (written by `scripts/phase3/h5_followup.py plan`)", "",
         "Old locations only. The baselines are the extended set: scan-1 frontier k = 2-6, 8, 16, 24, 32, 39, and the "
         "confidence stop with 0, 2, 3 or 4 minimum steps at every τ. 95% cluster-bootstrap CIs over locations.", ""]
    for split, title in (("val", "Validation (40 locations; also used to pick the policy)"),
                         ("eval", "Used evaluation half (148 locations; post hoc)")):
        t = old_table(split)
        L += [f"## {title}", "",
              "| H5 policy, cost | Score | Steps | Reference | Policy − reference | Policy − best mix | Policy − mix of fixed walks |",
              "|---|---|---|---|---|---|---|"]
        for c in COSTS:
            p = group_name("branch", c)
            ref, d, _, m = compare(t, p, EXTENDED_BASELINES)
            w, _ = versus_mixture(t, p, FIXED[1:])
            L.append(f"| {c} | {t.mean(p):.0f} | {t.mean(p, 'steps'):.1f} | `{ref}` | {f(d)} | {f(m)} | {f(w)} |")
        L.append("")
    x = t.get(PRIMARY)
    n = t.mean(PRIMARY, "steps")
    w = n - 4
    d = x - (1 - w) * t.get("frontier_s1_k4") - w * t.get("frontier_s1_k5")
    loc = d.groupby("loc").mean()
    j = t.raw.drop_duplicates("loc").set_index("loc").junction.astype(bool).reindex(loc.index)
    L += ["## Spread and sample size (used evaluation half)", "",
          f"Primary policy − mix of fixed k = 4 and 5 at its own {n:.1f} steps: {f(t.ci(d))}. "
          f"Per-location SD {loc.std():.0f}. Locations needed = ({Z} × SD / lead)².", "",
          "| True lead | Locations |", "|---|---|"]
    L += [f"| {lead:+.0f} | {np.ceil((Z * loc.std() / lead) ** 2):.0f} |" for lead in (80, loc.mean(), 40, 30)]
    keep = d.index.get_level_values("loc")
    for lab, k in (("junction", j[j].index), ("single-road", j[~j].index)):
        L += ["", f"On the {len(k)} {lab} graphs: {f(t.ci(d[keep.isin(k)]))}, SD {loc[k].std():.0f}, "
              f"{np.ceil((Z * loc[k].std() / 120) ** 2):.0f} locations to detect +120."]
    write("results_plan.md", L)


# ---------------------------------------------------------------------- train
def retrain(seeds: list[int], steps: int) -> None:
    from train import train_one

    for seed in seeds:
        data = load_data(seed)
        for c in COSTS:
            train_one(data, OUT, SIGNAL, c, 40, "belief", seed, steps, train_splits=("train", "eval"))
        del data
        torch.cuda.empty_cache()


def pick() -> None:
    """Primary cost of the retrained policy: largest val margin over the best mix of the extended baselines."""
    frames = []
    for seed in SEEDS:
        data = load_data(seed)
        runs = {k: v for k, v in run_paths(seed).items() if k.startswith(NEW)}
        frames.append(play(data, splits()["val"], seed, runs, ["never_move", *EXTENDED_BASELINES]))
        del data
        torch.cuda.empty_cache()
    t = table(pd.concat(frames, ignore_index=True))
    L = ["# H5 follow-up: retrained policies on validation (written by `scripts/phase3/h5_followup.py train`)", "",
         f"Signal `{SIGNAL}`, trained on 256 locations (train + used evaluation half). 40 validation locations. "
         "For picking a cost only, not a result.", "",
         "| Cost | Score | Steps | Policy − best mix of extended baselines |", "|---|---|---|---|"]
    margin = {}
    for c in COSTS:
        p = NEW + group_name(SIGNAL, c)
        m, _ = versus_mixture(t, p, EXTENDED_BASELINES)
        margin[c] = m[0]
        L.append(f"| {c} | {t.mean(p):.0f} | {t.mean(p, 'steps'):.1f} | {f(m)} |")
    best = max(margin, key=margin.get)
    L += ["", f"Picked cost: **{best}**."]
    (OUT / "selection.json").write_text(json.dumps({"signal": SIGNAL, "retrained_cost": best, "val_margin": margin}, indent=1),
                                        encoding="utf-8")
    write("results_retrain_val.md", L)


# ----------------------------------------------------------------------- test
def score_test(again: bool) -> None:
    dest = OUT / "eval" / "test.csv"
    locs = splits().get("test")
    if not locs:
        sys.exit("no test split: run freeze_splits.py --add-test after the build")
    if not (OUT / "selection.json").exists() or not (DEST / "README.md").exists():
        sys.exit("write the rule (experiments/H5_followup/README.md) and pick the retrained cost before scoring anything")
    if dest.exists() and not again:
        sys.exit(f"{dest} exists: the test split has been used. Pass --again only for a stated reason.")
    missing = [str(p) for s in SEEDS for p in run_paths(s).values() if not (p / "policy.pt").exists()]
    if missing:
        sys.exit(f"unfinished runs: {missing}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (OUT / "eval_ledger.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "again": again, "locations": len(locs),
                             "policies": list(run_paths(0))}) + "\n")
    frames = []
    for seed in SEEDS:
        data = load_data(seed, locations=locs)
        frames.append(play(data, locs, seed, run_paths(seed), ["never_move", *EXTENDED_BASELINES]))
        print(f"head seed {seed}: {len(locs)} locations scored", flush=True)
        del data
        torch.cuda.empty_cache()
    pd.concat(frames, ignore_index=True).to_csv(dest, index=False)


def verdict(d: tuple, m: tuple) -> str:
    if d[1] > 0 and m[1] > 0:
        return "**Pass**: both lower bounds are above 0."
    return "**H5 is negative**: at least one lower bound is not above 0, so learned stopping is not shown to beat the best simple stopping rule."


def report() -> None:
    t = table(pd.read_csv(OUT / "eval" / "test.csv", dtype={"loc": str}))
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    p, q = PRIMARY, NEW + group_name(SIGNAL, sel["retrained_cost"])
    n_loc = t.get(p).index.get_level_values("loc").nunique()
    ref, d, mix, m = compare(t, p, EXTENDED_BASELINES)
    L = ["# H5 follow-up: test result (written by `scripts/phase3/h5_followup.py report`)", "",
         f"{n_loc} new locations × 5 starts, 3 head seeds, scored once. 95% cluster-bootstrap CIs over locations, scores "
         "averaged over head seeds first. Rule: `README.md`, written before scoring.", "",
         "## Primary: the H5 policy, unchanged", "",
         f"`{p}`: {t.mean(p):.0f} points in {t.mean(p, 'steps'):.1f} steps.", "",
         "| Test | Opponent | Opponent score (steps) | Policy − opponent |", "|---|---|---|---|",
         f"| 1. Best baseline using ≤ its steps | {tag(ref)} | {t.mean(ref):.0f} ({t.mean(ref, 'steps'):.1f}) | {f(d)} |",
         f"| 2. Best mix at its steps | {tag(mix)} | {sum(w * t.mean(b) for b, w in mix):.0f} "
         f"({sum(w * t.mean(b, 'steps') for b, w in mix):.1f}) | {f(m)} |", "", verdict(d, m), "",
         "## Secondary: every policy", "",
         "`branch` = the H5 policies, unchanged. `re_terminal` = retrained on 256 locations with terminal-only reward. "
         f"The retrained policy's cost was picked on validation: **{sel['retrained_cost']}**. Uncorrected for multiple looks.", "",
         "| Policy | Score | Steps | − reference | − best mix | − mix of fixed walks | − original (k ≥ 8) reference | − frontier k = 39 | Road-axis views |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n in run_paths(0):
        r1, a, _, b = compare(t, n, EXTENDED_BASELINES)
        old = pick_reference(t, t.mean(n, "steps"), PARETO_BASELINES)
        raw = t.raw[t.raw.policy == n]
        mark = "**" if n in (p, q) else ""
        L.append(f"| {mark}`{n}`{mark} | {t.mean(n):.0f} | {t.mean(n, 'steps'):.1f} | {f(a)} | {f(b)} | "
                 f"{f(versus_mixture(t, n, FIXED[1:])[0])} | {f(t.diff(n, old))} | {f(t.diff(n, 'frontier_s1_k39'))} | "
                 f"{raw.axis_views.sum() / raw.views.sum():.0%} |")

    # opponents fixed on old data: no selection on the test locations
    dev = old_table("eval")
    dref, _, dmix, _ = compare(dev, p, EXTENDED_BASELINES)
    dm = sum(w * t.get(b) for b, w in dmix)
    ds = t.mean(p, "steps") - sum(w * t.mean(b, "steps") for b, w in dmix)
    L += ["", "## Secondary: primary policy, robustness", "",
          "The rule picks the opponent on the test locations themselves, which favours the baselines a little. "
          "Opponents picked on the used evaluation half instead:", "",
          f"- best baseline {tag(dref)}: {f(t.diff(p, dref))}, policy uses {t.mean(p, 'steps') - t.mean(dref, 'steps'):+.1f} steps",
          f"- best mix {tag(dmix)}: {f(t.ci(t.get(p) - dm))}, policy uses {ds:+.1f} steps", "",
          "| Subset | Locations | Primary − reference | Primary − best mix | Retrained − its best mix |", "|---|---|---|---|---|"]
    mq = versus_mixture(t, q, EXTENDED_BASELINES)[1]
    d1 = t.get(p) - t.get(ref)
    d2 = t.get(p) - sum(w * t.get(b) for b, w in mix)
    d3 = t.get(q) - sum(w * t.get(b) for b, w in mq)
    where = d1.index.get_level_values("loc")

    def row(lab: str, k: np.ndarray) -> str:
        return f"| {lab} | {where[k].nunique()} | {f(t.ci(d1[k]))} | {f(t.ci(d2[k]))} | {f(t.ci(d3[k]))} |"

    junction = t.raw.drop_duplicates("loc").set_index("loc").junction.astype(bool)
    is_j = junction.reindex(where).to_numpy()
    L += [row("All", np.ones(len(d1), bool)), row("Junction (named secondary hypothesis)", is_j), row("Single road", ~is_j)]
    raw = t.raw.set_index(["policy", "head_seed", "loc", "start"]).score.sort_index()
    for s in SEEDS:
        g = lambda n: raw[n, s].sort_index()  # noqa: E731, B023
        a, b, c = (g(p) - g(ref), g(p) - sum(w * g(x) for x, w in mix), g(q) - sum(w * g(x) for x, w in mq))
        L.append(f"| Head seed {s} | {n_loc} | {f(t.ci(a))} | {f(t.ci(b))} | {f(t.ci(c))} |")
    for k in (3, 5, 10):
        tops = [x.groupby("loc").mean().nlargest(k).index for x in (d1, d2, d3)]
        cells = " | ".join(f(t.ci(x[~where.isin(top)])) for x, top in zip((d1, d2, d3), tops))
        L.append(f"| Without the {k} most favourable (per column) | {n_loc - k} | {cells} |")
    gap = d2.groupby("loc").mean()
    jj = junction.reindex(gap.index).to_numpy()
    rng = np.random.default_rng(0)
    A, B = gap[jj].to_numpy(), gap[~jj].to_numpy()
    boots = [rng.choice(A, len(A)).mean() - rng.choice(B, len(B)).mean() for _ in range(2000)]
    L += ["", f"Junction minus single road (primary − best mix): {f((A.mean() - B.mean(), *np.quantile(boots, (.025, .975))))}. "
          f"Per-location SD of (primary − best mix): {gap.std():.0f}.", "",
          "## Baselines on the test locations", "", "| Baseline | Score | Steps |", "|---|---|---|"]
    L += [f"| `{b}` | {t.mean(b):.0f} | {t.mean(b, 'steps'):.1f} |"
          for b in sorted(["never_move", *EXTENDED_BASELINES], key=lambda b: t.mean(b, "steps"))]
    write("results.md", L)


def write(name: str, lines: list[str]) -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), f"\n-> {DEST / name}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("plan", "train", "test", "report"))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), help="train only")
    ap.add_argument("--total-steps", type=int, default=3_000_000, help="train only: env steps per run")
    ap.add_argument("--again", action="store_true", help="test only: repeat a used test (logged; say so in the write-up)")
    args = ap.parse_args()
    if args.stage == "plan":
        plan()
    elif args.stage == "train":
        retrain(args.seeds, args.total_steps)
        if all((p / "policy.pt").exists() for s in SEEDS for k, p in run_paths(s).items() if k.startswith(NEW)):
            pick()
    elif args.stage == "test":
        score_test(args.again)
        report()
    else:
        report()


if __name__ == "__main__":
    main()
