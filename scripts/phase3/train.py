"""Train one Tier-S policy with PPO (one head seed). `run_suite.py` calls this for the whole of Phase 3.

    uv run python scripts/phase3/train.py --arm phi_expected --cost 5 --seed 0
    uv run python scripts/phase3/train.py --arm branch --cost 5 --seed 0 --total-steps 300000   # quick look

Trains on the 108 train locations and logs the 40 val locations. The evaluation half is only read with
--train-splits train eval (H5 follow-up: it is used up as a test set, so it became training data).
Writes runs/phase3/train/<name>/{config.json, log.csv, policy.pt}. The final policy is kept (no
checkpoint selection on val). A finished run is skipped unless --force.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import RUNS, baseline_starts, load_data, run_name, splits

from georl.tier_s.policy import ActorCritic, greedy, sampler
from georl.tier_s.ppo import ARMS, PPOConfig, train
from georl.tier_s.sim import Sim, SimData


def train_one(data: SimData, out: Path, arm: str, cost: float, budget: int, memory: str, seed: int,
              total_steps: int, hist_len: int = 8, look_ratio: float = 1.0, force: bool = False,
              train_splits: tuple[str, ...] = ("train",)) -> Path:
    path = out / "train" / run_name(arm, cost, budget, memory, seed, look_ratio)
    cfg = PPOConfig(arm=arm, cost_look=cost * look_ratio, cost_move=cost, total_steps=total_steps)
    spec = {"arm": arm, "cost": cost, "look_ratio": look_ratio, "budget": budget, "memory": memory,
            "seed": seed, "hist_len": hist_len, "ppo": asdict(cfg),
            "train_splits": list(train_splits)}
    if (path / "policy.pt").exists() and not force:
        old = json.loads((path / "config.json").read_text(encoding="utf-8"))
        old.setdefault("train_splits", ["train"])  # runs from before the splits were frozen
        if {k: old.get(k) for k in spec} != spec:
            raise SystemExit(f"{path} was trained with different settings; pass --force or use another --out")
        print(f"skip {path.name} (done)", flush=True)
        return path
    path.mkdir(parents=True, exist_ok=True)
    (path / "policy.pt").unlink(missing_ok=True)  # an interrupted retrain must not look finished

    sp = splits()
    sim = Sim(data, budget, hist_len)
    torch.manual_seed(seed)
    net = ActorCritic(memory, hist_len, data.view_feats).to(data.device)
    _, node, h = baseline_starts(data, sp["val"])
    rows: list[dict] = []

    def evaluate(net: ActorCritic) -> dict[str, float]:
        res = {}
        for tag, act in (("val", greedy(net)),
                         ("val_sampled", sampler(net, torch.Generator(device=data.device).manual_seed(0)))):
            r = sim.run_episodes(act, node, h)
            pay = r["score"] - cfg.cost_look * (r["steps"] - r["moves"]) - cfg.cost_move * r["moves"]
            res |= {f"{tag}_score": float(r["score"].mean()), f"{tag}_steps": float(r["steps"].mean()),
                    f"{tag}_moves": float(r["moves"].mean()), f"{tag}_objective": float(np.mean(pay))}
        return res

    def log(row: dict) -> None:
        rows.append(row)
        pd.DataFrame(rows).to_csv(path / "log.csv", index=False)

    if data.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    used = train(sim, net, cfg, data.loc_tensor([l for k in train_splits for l in sp[k]]), seed, evaluate, log)
    spec |= {"env_steps": used, "seconds": round(time.time() - t0, 1),
             "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if data.device.type == "cuda" else 0,
             "calibrated": data.calibrated}
    (path / "config.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    torch.save(net.state_dict(), path / "policy.pt.tmp")
    (path / "policy.pt.tmp").replace(path / "policy.pt")
    z = rows[-1]
    print(f"{path.name}: val {z['val_score']:.0f} pts, {z['val_steps']:.1f} steps | sampled {z['val_sampled_score']:.0f}, "
          f"{z['val_sampled_steps']:.1f} | {used / 1e6:.2f}M env steps in {spec['seconds']:.0f}s, "
          f"{spec['peak_vram_gb']} GB", flush=True)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=ARMS, default="phi_expected")
    ap.add_argument("--cost", type=float, default=5.0, help="points per step")
    ap.add_argument("--look-ratio", type=float, default=1.0, help="rotate cost as a multiple of --cost (cost tiers)")
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--memory", choices=("belief", "stack"), default="belief")
    ap.add_argument("--hist-len", type=int, default=8, help="views kept by --memory stack")
    ap.add_argument("--seed", type=int, default=0, help="head seed; also seeds PPO")
    ap.add_argument("--total-steps", type=int, default=3_000_000)
    ap.add_argument("--out", type=Path, default=RUNS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--train-splits", nargs="+", choices=("train", "eval"), default=["train"],
                    help="eval = the evaluation half used up by H5; follow-up runs only, never tested on again")
    a = ap.parse_args()
    train_one(load_data(a.seed, stack=a.memory == "stack"), a.out, a.arm, a.cost, a.budget, a.memory, a.seed,
              a.total_steps, a.hist_len, a.look_ratio, a.force, tuple(a.train_splits))


if __name__ == "__main__":
    main()
