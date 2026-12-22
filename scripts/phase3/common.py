"""Shared paths, splits and loaders for the Phase 3 (Tier-S RL) scripts.

Splits come from the frozen experiments/splits.json (see georl.splits). The Phase 2 calibration half
(148 locations) is divided into `train` (108, PPO episodes) and `val` (40, learning curves and every
selection). The evaluation half was used once by `evaluate.py --split eval`; since then it is training
data for the H5 follow-up, whose own test locations are only touched by `h5_followup.py test`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from georl.envs.mapillary_env import MapillaryWorld, make_e2  # noqa: E402
from georl.envs.pano_render import view_id  # noqa: E402
from georl.splits import load_splits, original_locations  # noqa: E402
from georl.tier_s.policy import ActorCritic  # noqa: E402
from georl.tier_s.sim import Sim, SimData, confstop_policy, frontier_policy  # noqa: E402

RUNS = ROOT / "runs" / "phase3"
BASELINES = ROOT / "runs" / "phase2" / "baselines" / "episodes.csv"
SHORT_CSVS = "episodes_short_s*.csv"  # next to BASELINES, from baseline_study.py --short
FUSION_FIT = ROOT / "runs" / "phase2" / "fusion_fit.json"
EXP = ROOT / "experiments"
SEEDS = (0, 1, 2)
KS = (8, 16, 24, 32, 39)
TAUS = (1500, 2000, 2500, 3000, 3250, 3500, 3750, 4000, 4250, 4500)
PARETO_BASELINES = [f"frontier_s1_k{k}" for k in KS] + [f"confstop_s1_t{t}" for t in TAUS]
# H5 follow-up (docs/H5_followups.md): the baselines the registered set above left out
SHORT_KS = (2, 3, 4, 5, 6)
MIN_STEPS = (2, 3, 4)
SHORT_BASELINES = ([f"frontier_s1_k{k}" for k in SHORT_KS]
                   + [f"confstop_s1_m{m}_t{t}" for m in MIN_STEPS for t in TAUS])
EXTENDED_BASELINES = SHORT_BASELINES + PARETO_BASELINES
COSTS = (0, 2, 5, 10, 20)      # points per step (H5 sweep)
H4_COST = 5
H7_BUDGETS = (8, 16, 24, 40)
PCA_DIM = 128
DEG_NORM = 6  # max node degree of the original 296 locations; policies see degree / DEG_NORM on any world


def calibrated_fusion() -> tuple[float, float]:
    """Seed-mean of the Mapillary joint fit, as in baseline_study.py (about 0.36, 0.90)."""
    fits = json.loads(FUSION_FIT.read_text(encoding="utf-8"))["seeds"].values()
    return tuple(float(np.mean([f["joint best β"][k] for f in fits])) for k in ("alpha", "beta"))


def splits() -> dict[str, list[str]]:
    """The frozen splits; check_sim.py checks them against the baseline CSV."""
    return load_splits()


def view_features(world: MapillaryWorld, train_locs: list[str]) -> np.ndarray:
    """StreetCLIP embeddings (V, PCA_DIM) aligned with the log-prob rows; PCA fitted on train views only."""
    emb, is_train = np.zeros((len(world.row), 768), np.float32), np.zeros(len(world.row), bool)
    found, train = np.zeros(len(world.row), bool), set(train_locs)
    for loc in world.loc_ids:
        stem = f"mly_{int(loc):02d}.npy"
        ids = np.load(world.root / "emb" / f"ids_{stem}", allow_pickle=True).astype(str)
        e = np.load(world.root / "emb" / f"emb_{stem}")
        rows = np.array([world.row.get(v, -1) for v in ids])
        ok = rows >= 0
        emb[rows[ok]], found[rows[ok]] = e[ok], True
        is_train[rows[ok]] = loc in train
    need = [n for l in world.locations.values() for n in l.graph.nodes for h in l.headings
            if not found[world.row[view_id(n, h, 1.0)]]]
    if need:
        sys.exit(f"{len(need)} cached log-prob rows have no embedding; re-run scripts/phase2/embed_views.py")
    mu = emb[is_train].mean(0)
    x = emb[is_train] - mu
    _, vecs = np.linalg.eigh(x.T @ x / len(x))
    z = (emb - mu) @ vecs[:, ::-1][:, :PCA_DIM]
    return z / z[is_train].std(0)


def load_data(head_seed: int, stack: bool = False, device: str | None = None,
              locations: list[str] | None = None) -> SimData:
    """Simulator data for `locations` (default: the original 296, so new builds change nothing)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print("WARNING: no CUDA device, running on the CPU (much slower)", flush=True)
    world = MapillaryWorld(head_seed=head_seed, locations=locations or original_locations())
    feats = view_features(world, splits()["train"]) if stack else None
    data = SimData(world, device, calibrated_fusion(), feats, deg_norm=DEG_NORM)
    if locations is None and data.max_deg != DEG_NORM:
        sys.exit(f"DEG_NORM should be {data.max_deg}: trained policies depend on it")
    return data


def baseline_policy(sim: Sim, name: str):
    """Simulator version of a fixed-budget or confidence-stop baseline, from its name."""
    parts = name.split("_")
    if name == "never_move":
        return frontier_policy(sim, 0)
    if parts[0] == "frontier" and parts[1] == "s1":
        return frontier_policy(sim, int(parts[2][1:]))
    if parts[0] == "confstop" and parts[1] == "s1":
        return confstop_policy(sim, int(parts[-1][1:]), int(parts[2][1:]) if len(parts) == 4 else 0)
    raise ValueError(name)


def baseline_starts(data: SimData, loc_ids: list[str], n: int = 5) -> tuple[pd.DataFrame, torch.Tensor, torch.Tensor]:
    """The baseline study's starts for these locations: (loc / start / junction table, node, heading index)."""
    env = make_e2(data.world, 40)
    rows, node, h = [], [], []
    for loc in loc_ids:
        for k in range(n):
            o = env.reset_to(loc, seed=int(loc) * 1000 + k)
            rows.append({"loc": loc, "start": k, "junction": data.world.locations[loc].has_junction})
            node.append(data.gidx[(data.loc_index[loc], o.node_id)])
            h.append(int(round(o.heading_deg / (360.0 / data.n_head))))
    return pd.DataFrame(rows), torch.tensor(node, device=data.device), torch.tensor(h, device=data.device)


def load_baselines(split: str | None = None, policies: list[str] | None = None) -> pd.DataFrame:
    if not BASELINES.exists():
        sys.exit(f"{BASELINES} missing; run scripts/phase2/baseline_study.py --fusion phase1")
    cols = ["head_seed", "loc", "start", "split", "junction", "policy", "score", "distance_km", "steps", "moves"]
    b = pd.concat([pd.read_csv(p, dtype={"loc": str}, usecols=cols)
                   for p in [BASELINES, *sorted(BASELINES.parent.glob(SHORT_CSVS))]], ignore_index=True)
    if split is not None:
        b = b[b["loc"].isin(splits()[split])]
    return b if policies is None else b[b.policy.isin(policies)]


# ----------------------------------------------------------------- runs
def run_name(arm: str, cost: float, budget: int, memory: str, seed: int, look_ratio: float = 1.0) -> str:
    look = "" if look_ratio == 1.0 else f"_look{look_ratio:g}"
    return f"{arm}_c{cost:g}{look}_b{budget}_{memory}_s{seed}"


def group_name(arm: str, cost: float, budget: int = 40, memory: str = "belief") -> str:
    """Policy name in the evaluation CSVs: a run name without its seed."""
    return run_name(arm, cost, budget, memory, 0)[: -len("_s0")]


def load_run(path: Path, data: SimData) -> tuple[dict, ActorCritic, Sim]:
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    net = ActorCritic(cfg["memory"], cfg["hist_len"], data.view_feats).to(data.device)
    net.load_state_dict(torch.load(path / "policy.pt", map_location=data.device, weights_only=True))
    return cfg, net.eval(), Sim(data, cfg["budget"], cfg["hist_len"])


def done_runs(out: Path) -> list[Path]:
    return sorted(p.parent for p in (out / "train").glob("*/policy.pt"))
