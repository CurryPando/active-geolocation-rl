"""E1 / E2 envs over a tiny synthetic Mapillary data directory."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from georl.envs.base import Commit, Move, Rotate, Zoom
from georl.envs.mapillary_env import MapillaryWorld, make_e1, make_e2
from georl.envs.mapillary_graph import PanoGraph, PanoNode
from georl.envs.pano_render import headings, view_id
from georl.eval.harness import run_episode
from georl.perception.provider import BeliefGuessProvider
from georl.policies.baselines import LookAround, NeverMove, RandomWalk

HS = headings(8)
CELLS = [[48.0, 11.0], [-33.9, 151.2], [40.7, -74.0]]


def _graph(lat0: float, lon0: float) -> PanoGraph:
    """a - b - c running east, d north of b: b is a junction."""
    pos = {"a": (0, 0), "b": (0, 1), "c": (0, 2), "d": (1, 1)}
    nodes = {f"{k}{lat0:.0f}": PanoNode(f"{k}{lat0:.0f}", lat0 + 2e-4 * r, lon0 + 2e-4 * c, 0.0, "s", 0, "u")
             for k, (r, c) in pos.items()}
    g = PanoGraph(nodes, {k: {} for k in nodes})
    sfx = f"{lat0:.0f}"
    for a, b in [("a", "b"), ("b", "c"), ("b", "d")]:
        g.add_edge(a + sfx, b + sfx)
    return g


@pytest.fixture()
def world_dir(tmp_path):
    root = tmp_path / "mapillary"
    (root / "graphs").mkdir(parents=True)
    (root / "views").mkdir()
    (root / "cell_logp").mkdir()
    (root / "cells.json").write_text(json.dumps({"centers": CELLS, "keys": ["x"] * 3, "counts": [1] * 3}))
    ids, rows, manifest = [], [], []
    for loc, (lat, lon, true_cell) in {"0000": (48.0, 11.0, 0), "0001": (-33.9, 151.2, 1)}.items():
        g = _graph(lat, lon)
        g.to_json(root / "graphs" / f"{loc}.json", meta={"seed": {"country": "XX"}, "stats": {"n_junctions": 1}})
        views = {}
        with zipfile.ZipFile(root / "views" / f"{loc}.zip", "w") as zf:
            for n in g.nodes:
                for h in HS:
                    vid = view_id(n, h, 1.0)
                    zf.writestr(f"{vid}.jpg", vid.encode())
                    views[vid] = {"node": n, "heading": h, "zoom": 1.0}
                    lp = np.full(3, -3.0)
                    # only the c-node views facing north point at the true cell; others are ambiguous
                    lp[true_cell] = -0.1 if (n.startswith("c") and h == 0.0) else -3.0
                    ids.append(vid)
                    rows.append(lp)
            zf.writestr("views.json", json.dumps({"headings": HS, "zooms": [1.0], "views": views, "missing_nodes": {}}))
        manifest.append({"loc_id": loc, "status": "ok"})
    manifest.append({"loc_id": "0002", "status": "no_panos"})
    np.save(root / "cell_logp" / "ids.npy", np.array(ids))
    np.save(root / "cell_logp" / "s0.npy", np.array(rows, dtype=np.float16))
    (root / "cell_logp" / "s0.json").write_text(json.dumps({"cells": str(root / "cells.json")}))
    (root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in manifest))
    return root


def test_world_loads_ok_locations(world_dir):
    w = MapillaryWorld(world_dir)
    assert w.loc_ids == ["0000", "0001"]
    assert w.cells.shape == (3, 2)
    loc = w.locations["0000"]
    assert len(loc.graph) == 4 and loc.headings == tuple(HS) and loc.has_junction and loc.country == "XX"


def test_e2_rotate_move_and_truth(world_dir):
    env = make_e2(MapillaryWorld(world_dir), step_budget=5)
    obs = env.reset_to("0000", start_node="b48", heading_deg=0.0)
    truth = env.truth
    assert obs.node_id == "b48" and obs.heading_deg == 0.0
    assert {n for n, _ in obs.neighbors} == {"a48", "c48", "d48"}
    assert obs.features["cell_loglik"].dtype == np.float32
    assert obs.features["view_id"] == view_id("b48", 0.0, 1.0)

    r = env.step(Rotate(100.0))  # snaps to +90
    assert r.obs.heading_deg == 90.0
    r = env.step(Move("c48"))  # c is east of b: camera faces the travel direction
    assert r.obs.node_id == "c48" and r.obs.heading_deg == 90.0
    assert env.truth == truth  # moving never moves the target
    r = env.step(Move("a48"))  # not adjacent to c: step wasted, error reported
    assert r.obs.node_id == "c48" and "error" in r.info and r.obs.step == 3
    r = env.step(Zoom(2.0))  # not rendered
    assert "error" in r.info and r.obs.zoom == 1.0
    r = env.step(Commit(*truth))
    assert r.done and r.info["score"] == pytest.approx(5000.0)


def test_e1_has_no_moves(world_dir):
    env = make_e1(MapillaryWorld(world_dir), step_budget=3)
    obs = env.reset_to("0000", start_node="b48", heading_deg=0.0)
    assert obs.neighbors == ()
    r = env.step(Move("c48"))
    assert r.obs.node_id == "b48" and "error" in r.info  # unsupported -> invalid, step consumed
    assert r.obs.step == 1


def test_reset_seed_is_deterministic_and_covers_locations(world_dir):
    env = make_e2(MapillaryWorld(world_dir))
    a = [(env.reset(s).node_id, env.location.loc_id) for s in range(20)]
    b = [(env.reset(s).node_id, env.location.loc_id) for s in range(20)]
    assert a == b
    assert {loc for _, loc in a} == {"0000", "0001"}


def test_center_start_and_images(world_dir):
    env = make_e2(MapillaryWorld(world_dir), start="center", serve_images=True)
    obs = env.reset_to("0001", heading_deg=0.0)
    assert obs.node_id == "b-34"  # nearest node to the centroid
    assert obs.image == view_id("b-34", 0.0, 1.0).encode()
    env.close()


def test_harness_runs_baselines(world_dir):
    world = MapillaryWorld(world_dir)
    for env, policy in [(make_e1(world, 10), LookAround(8)), (make_e2(world, 10), RandomWalk(6)), (make_e2(world, 10), NeverMove())]:
        prov = BeliefGuessProvider(env.cells, decoder="argmax")
        rec = run_episode(env, policy, prov, seed=3)
        assert rec.outcome == "commit" and rec.forced_reason is None and 0 <= rec.score <= 5000


def test_clue_view_flips_the_belief(world_dir):
    """Walking to c and looking north finds the clue; the argmax guess becomes the true cell."""
    world = MapillaryWorld(world_dir)
    env = make_e2(world, 10)
    prov = BeliefGuessProvider(env.cells, decoder="argmax")
    prov.reset()
    obs = env.reset_to("0001", start_node="a-34", heading_deg=90.0)
    prov.observe(obs)
    for a in [Move("b-34"), Move("c-34"), Rotate(-90.0)]:
        obs = env.step(a).obs
        prov.observe(obs)
    assert obs.node_id == "c-34" and obs.heading_deg == 0.0
    assert tuple(prov.guess()) == tuple(CELLS[1])


# ------------------------------------------------------------------ explorers
from georl.policies.explorers import ConfidenceStop, FrontierExplorer, OracleExplorer  # noqa: E402


def _run(env, policy, loc, node, heading, decoder="argmax"):
    prov = BeliefGuessProvider(env.cells, decoder=decoder)
    from georl.envs.wrappers import ForcedCommitWrapper

    e = ForcedCommitWrapper(env, prov)
    prov.reset()
    policy.reset(0)
    obs = env.reset_to(loc, start_node=node, heading_deg=heading)
    e._last_obs = obs
    prov.observe(obs)
    acts = []
    while True:
        a = policy.act(obs, prov)
        acts.append(a)
        r = e.step(a)
        if r.done:
            return r.info, acts, prov
        assert "error" not in r.info, r.info
        obs = r.obs
        prov.observe(obs)


def test_oracle_walks_to_the_clue(world_dir):
    env = make_e2(MapillaryWorld(world_dir), 10)
    info, acts, _ = _run(env, OracleExplorer(env), "0001", "a-34", 90.0)
    # a -> b -> c, arrive facing east (90), turn twice to north (0), commit
    assert [type(a).__name__ for a in acts] == ["Move", "Move", "Rotate", "Rotate", "Commit"]
    assert info["forced_reason"] is None and info["score"] > 4990


def test_oracle_respects_budget_and_e1(world_dir):
    world = MapillaryWorld(world_dir)
    env = make_e2(world, 3)  # the clue costs 4 steps: unreachable
    info, acts, _ = _run(env, OracleExplorer(env), "0001", "a-34", 90.0)
    assert len(acts) <= 4 and info["forced_reason"] is None
    env1 = make_e1(world, 10)
    info, acts, _ = _run(env1, OracleExplorer(env1), "0001", "a-34", 90.0)
    assert not any(isinstance(a, Move) for a in acts) and info["forced_reason"] is None


def test_frontier_explorer_covers_graph_without_errors(world_dir):
    env = make_e2(MapillaryWorld(world_dir), 40)
    pol = FrontierExplorer(n_steps=39, scan=1)
    info, acts, _ = _run(env, pol, "0000", "a48", 90.0)
    assert set(pol.seen) == {"a48", "b48", "c48", "d48"}
    assert info["forced_reason"] is None
    # E1: scans the 8 headings (7 rotations), then has nothing left and commits
    env1 = make_e1(MapillaryWorld(world_dir), 40)
    info, acts, _ = _run(env1, FrontierExplorer(n_steps=39, scan=8), "0000", "b48", 0.0)
    assert [type(a).__name__ for a in acts] == ["Rotate"] * 7 + ["Commit"]


def test_confidence_stop_thresholds(world_dir):
    world = MapillaryWorld(world_dir)
    env = make_e2(world, 20)
    info, acts, _ = _run(env, ConfidenceStop(FrontierExplorer(19), tau=0.0, cells=world.cells), "0000", "a48", 0.0)
    assert len(acts) == 1  # commits immediately
    info, acts, _ = _run(env, ConfidenceStop(FrontierExplorer(19), tau=5001.0, cells=world.cells), "0000", "a48", 0.0)
    assert len(acts) > 1


def test_donor_env_serves_another_locations_views(world_dir):
    from georl.envs.mapillary_env import DonorPanoGraphEnv

    world = MapillaryWorld(world_dir)
    env = DonorPanoGraphEnv(world, 10, allow_move=True)
    assert env.donor == {"0000": "0001", "0001": "0000"}
    obs = env.reset_to("0001", start_node="c-34", heading_deg=0.0)
    # c-34 is index 2 of sorted(a,b,c,d) -> donor c48, whose north view points at cell 0, not the true cell 1
    assert int(np.argmax(obs.features["cell_loglik"])) == 0
    assert env.truth == (world.locations["0001"].graph.nodes["c-34"].lat, world.locations["0001"].graph.nodes["c-34"].lon)
