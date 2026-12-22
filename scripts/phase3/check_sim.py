"""Gate for Phase 3: the batched simulator must reproduce the logged Phase 2 baselines.

Replays the scan-1 frontier explorer, its side-facing ablation and the confidence stop from the
same starts as `baseline_study.py`, and compares steps, moves and scores episode by episode. Also
checks that the train / val / eval split matches the CSV. Exits non-zero on any failure.

    uv run python scripts/phase3/check_sim.py
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch
from common import KS, SEEDS, SHORT_BASELINES, TAUS, baseline_policy, baseline_starts, load_baselines, load_data, splits

from georl.tier_s.sim import Sim, confstop_policy, frontier_policy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--max-mismatch", type=float, default=0.001,
                    help="allowed share of differing episodes (float32 ties at a confidence threshold)")
    args = ap.parse_args()
    logged, failed = load_baselines(), False
    for seed in args.seeds:
        data = load_data(seed)
        sp = splits()
        csv_eval = set(logged[logged.split == "eval"]["loc"])
        if set(sp["eval"]) != csv_eval or set(sp["train"]) | set(sp["val"]) != set(logged["loc"]) - csv_eval:
            sys.exit("split mismatch: the locations on disk differ from the ones baseline_study.py used")
        tab, node, h = baseline_starts(data, data.loc_ids)
        sim, side = Sim(data), Sim(data, arrive_offset=2)
        jobs = [(f"frontier_s1_k{k}", sim, frontier_policy(sim, k)) for k in KS]
        jobs += [("frontier_side_s1_k39", side, frontier_policy(side, 39))]
        jobs += [(f"confstop_s1_t{t}", sim, confstop_policy(sim, t)) for t in TAUS]
        have = set(logged[logged.head_seed == seed].policy)
        jobs += [(n, sim, baseline_policy(sim, n)) for n in SHORT_BASELINES if n in have]
        if not have.issuperset(SHORT_BASELINES):
            print("note: short budgets not all logged; run baseline_study.py --short --fusion phase1", flush=True)
        for name, sm, pol in jobs:
            t0 = time.time()
            r = sm.run_episodes(pol, node, h)
            dt = time.time() - t0
            _, r["score"] = sm.exact_scores(node, r["cell"])
            m = tab.assign(score=r["score"], steps=r["steps"], moves=r["moves"]).merge(
                logged[(logged.policy == name) & (logged.head_seed == seed)], on=["loc", "start"], suffixes=("", "_log"))
            if len(m) != len(tab):
                sys.exit(f"{name}: {len(m)} of {len(tab)} starts found in the baseline CSV")
            bad = ((m.score - m.score_log).abs() > 1e-3) | (m.steps != m.steps_log) | (m.moves != m.moves_log)
            ok = bad.mean() <= args.max_mismatch
            failed |= not ok
            print(f"seed {seed} {name:22s} {'ok  ' if ok else 'FAIL'} {int(bad.sum())}/{len(m)} differ, "
                  f"mean {np.mean(m.score):.1f} vs {np.mean(m.score_log):.1f}  ({dt:.1f}s)", flush=True)
        del data, sim, side, jobs, pol, sm
        torch.cuda.empty_cache()
    sys.exit("simulator does NOT match the logged baselines" if failed else 0)


if __name__ == "__main__":
    main()
