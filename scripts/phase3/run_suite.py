"""Run Phase 3 training on the laptop: H4, then H5, then H7. Never touches the evaluation half.

    uv run python scripts/phase3/run_suite.py --smoke    # about a minute: whole pipeline, tiny runs, val only
    uv run python scripts/phase3/run_suite.py            # the real thing
    uv run python scripts/phase3/run_suite.py --stages h5 h7

Stages (finished runs are skipped, so an interrupted suite resumes where it stopped):

    h4  4 arms (terminal, phi_expected, phi_argmax, branch) at 5 points per step
        -> recipe = the arm with the best final val objective
    h5  recipe x step costs {0, 2, 5, 10, 20}
        -> primary cost = largest val margin over the baselines at matched steps
    h7  recipe x {belief, stack} memory x budgets {8, 16, 24, 40}, step cost 0

Choices are written to runs/phase3/selection.json. Runs go one at a time: a single run already
keeps the GPU at ~100%, so parallel runs would not finish sooner.

Afterwards: analyse.py --split val to look at tuning-split tables, then evaluate.py --split eval
(once) and analyse.py --split eval.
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
from common import COSTS, H4_COST, H7_BUDGETS, RUNS, SEEDS, group_name, load_data

from georl.tier_s.ppo import ARMS
from train import train_one


def save_selection(out: Path, **kw) -> dict:
    path = out / "selection.json"
    sel = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    sel |= kw
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sel, indent=1), encoding="utf-8")
    return sel


def run_grid(out: Path, seeds: list[int], grid: list[dict], steps: int, stack: bool = False) -> None:
    for seed in seeds:
        data = load_data(seed, stack=stack)
        for spec in grid:
            train_one(data, out, seed=seed, total_steps=steps, **spec)
        del data
        torch.cuda.empty_cache()


def pick_recipe(out: Path, seeds: list[int]) -> str:
    """Best final val objective (mean of the last 3 evaluations, then over seeds)."""
    res = {a: float(np.mean([pd.read_csv(out / "train" / f"{group_name(a, H4_COST)}_s{s}" / "log.csv")
                             .val_objective.tail(3).mean() for s in seeds])) for a in ARMS}
    best = max(res, key=res.get)
    print(f"H4 val objective: { {a: round(v) for a, v in res.items()} } -> recipe {best}", flush=True)
    save_selection(out, recipe=best, recipe_val_objective=res)
    return best


def refresh_val(out: Path) -> None:
    """Re-evaluate every finished run on val, for selection and `analyse.py --split val`."""
    from evaluate import evaluate

    (out / "eval").mkdir(parents=True, exist_ok=True)
    evaluate(out, "val").to_csv(out / "eval" / "val.csv", index=False)


def pick_cost(out: Path, recipe: str, costs: list[float]) -> None:
    """Largest val margin over the best baseline mixture at the same mean steps."""
    from analyse import load_table, versus_mixture

    refresh_val(out)
    t = load_table(out, "val")
    res = {c: versus_mixture(t, group_name(recipe, c))[0][0] for c in costs}
    best = max(res, key=res.get)
    print(f"H5 val margin by cost: { {c: round(v) for c, v in res.items()} } -> primary cost {best}", flush=True)
    save_selection(out, primary_cost=best, cost_val_margin={str(c): v for c, v in res.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", choices=("h4", "h5", "h7"), default=["h4", "h5", "h7"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--total-steps", type=int, default=3_000_000, help="env steps per run")
    ap.add_argument("--recipe", choices=ARMS, default=None, help="override the arm used by h5 / h7")
    ap.add_argument("--out", type=Path, default=RUNS)
    ap.add_argument("--smoke", action="store_true", help="1 seed, 60k steps, 2 costs, 2 budgets, separate output dir")
    args = ap.parse_args()
    costs, budgets = list(COSTS), list(H7_BUDGETS)
    if args.smoke:
        args.out, args.seeds, args.total_steps = RUNS.with_name("phase3_smoke"), [0], 60_000
        costs, budgets = [0, 5], [8, 40]
    out, t0 = args.out, time.time()
    if (out / "eval" / "eval.csv").exists():
        sys.exit(f"{out / 'eval' / 'eval.csv'} exists: the evaluation half has been used. Train follow-ups under another --out.")

    if "h4" in args.stages:
        run_grid(out, args.seeds, [dict(arm=a, cost=H4_COST, budget=40, memory="belief") for a in ARMS], args.total_steps)
        pick_recipe(out, args.seeds)
    if args.recipe:
        save_selection(out, recipe=args.recipe, recipe_override=True)
    sel_path = out / "selection.json"
    if not sel_path.exists():
        sys.exit("no recipe yet: run the h4 stage first, or pass --recipe")
    recipe = json.loads(sel_path.read_text(encoding="utf-8"))["recipe"]
    if "h5" in args.stages:
        run_grid(out, args.seeds, [dict(arm=recipe, cost=c, budget=40, memory="belief") for c in costs], args.total_steps)
        pick_cost(out, recipe, costs)
    if "h7" in args.stages:
        run_grid(out, args.seeds, [dict(arm=recipe, cost=0, budget=b, memory=m) for b in budgets for m in ("belief", "stack")],
                 args.total_steps, stack=True)
        refresh_val(out)
    print(f"suite done in {(time.time() - t0) / 60:.1f} min; val.csv is up to date. "
          f"Look at it with: analyse.py --split val --out {out}", flush=True)


if __name__ == "__main__":
    main()
