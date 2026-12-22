"""Evaluate every finished Tier-S run on one split, from the baseline study's starts (5 per location).

    uv run python scripts/phase3/evaluate.py --split val     # as often as you like
    uv run python scripts/phase3/evaluate.py --split eval    # ONCE, after run_suite.py has finished

Policies act greedily. Scores use the environment's geodesic; the simulator is checked against the
logged baselines by check_sim.py. The eval split needs runs/phase3/selection.json (so choices were
made on val first), refuses to run twice without --again, and logs every use to eval_ledger.jsonl.

Writes runs/phase3/eval/<split>.csv: one row per (policy, head seed, location, start).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from common import RUNS, baseline_starts, done_runs, load_data, load_run, splits

from georl.tier_s.policy import greedy
from georl.tier_s.sim import Sim, frontier_policy


def evaluate(out: Path, split: str) -> pd.DataFrame:
    by_seed: dict[int, list[Path]] = defaultdict(list)
    for p in done_runs(out):
        by_seed[json.loads((p / "config.json").read_text(encoding="utf-8"))["seed"]].append(p)
    if not by_seed:
        sys.exit(f"no finished runs under {out / 'train'}; run run_suite.py first")
    frames = []
    for seed, paths in sorted(by_seed.items()):
        data = load_data(seed, stack=any("_stack_" in p.name for p in paths))
        tab, node, h = baseline_starts(data, splits()[split])
        side = Sim(data, arrive_offset=2)
        # heading-share references (their scores are already in the baseline CSV)
        jobs = [("ref_frontier_s1_k39", Sim(data), frontier_policy(Sim(data), 39)),
                ("ref_frontier_side_s1_k39", side, frontier_policy(side, 39))]
        for p in paths:
            _, net, sim = load_run(p, data)
            jobs.append((p.name.rsplit("_s", 1)[0], sim, greedy(net)))
        for name, sim, act in jobs:
            r = sim.run_episodes(act, node, h)
            km, score = sim.exact_scores(node, r["cell"])
            frames.append(tab.assign(policy=name, head_seed=seed, score=score, distance_km=km,
                                     **{k: r[k] for k in ("steps", "moves", "views", "axis_views", "side_views")}))
        print(f"head seed {seed}: {len(jobs)} policies x {len(tab)} starts", flush=True)
        del data, side, jobs, sim, act, net
        torch.cuda.empty_cache()
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("val", "eval"), default="val")
    ap.add_argument("--out", type=Path, default=RUNS)
    ap.add_argument("--again", action="store_true", help="repeat an eval-half evaluation (logged; say so in the write-up)")
    args = ap.parse_args()
    dest = args.out / "eval" / f"{args.split}.csv"
    if args.split == "eval":
        if not (args.out / "selection.json").exists():
            sys.exit("no selection.json: finish run_suite.py first, so every choice is fixed on val")
        if dest.exists() and not args.again:
            sys.exit(f"{dest} exists. PLAN.md: evaluate once on the eval half. Pass --again only for a stated reason.")
        with (args.out / "eval_ledger.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "again": args.again,
                                "runs": [p.name for p in done_runs(args.out)]}) + "\n")
    df = evaluate(args.out, args.split)
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
