"""Tier-S simulator, policy and PPO on the synthetic Mapillary world (CPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_mapillary_env import world_dir  # noqa: E402, F401  (fixture)

from georl.envs.base import Commit, Move, Rotate  # noqa: E402
from georl.envs.mapillary_env import MapillaryWorld, make_e2  # noqa: E402
from georl.perception.provider import BeliefGuessProvider  # noqa: E402
from georl.policies.explorers import ConfidenceStop, FrontierExplorer  # noqa: E402
from georl.rewards.shaping import phi_true  # noqa: E402
from georl.tier_s.policy import ActorCritic  # noqa: E402
from georl.tier_s.ppo import ARMS, PPOConfig, branch_samples, train  # noqa: E402
from georl.tier_s.sim import CALIBRATED, COMMIT, LEFT, MOVE0, RIGHT, Sim, SimData  # noqa: E402


@pytest.fixture()
def data(world_dir):  # noqa: F811
    w = MapillaryWorld(world_dir)
    return SimData(w, "cpu", view_feats=np.random.default_rng(0).normal(size=(len(w.row), 8)))


def _start(sim, env, obs):
    d = sim.d
    g = d.gidx[(d.loc_index[env.location.loc_id], obs.node_id)]
    return sim.start(torch.tensor([g]), torch.tensor([int(obs.heading_deg // 45)]))


def test_random_actions_match_the_real_env(data):
    """Same views, belief, guess, map features and score as PanoGraphEnv + BeliefGuessProvider."""
    rng, sim = np.random.default_rng(1), Sim(data, budget=12)
    for ep in range(30):
        env = make_e2(data.world, 12)
        prov = BeliefGuessProvider(env.cells, *CALIBRATED, decoder="argmax")
        stop, fr = ConfidenceStop(FrontierExplorer(99, scan=1), 9e9, env.cells), FrontierExplorer(99, scan=1)
        obs = env.reset(ep)
        s = _start(sim, env, obs)
        for _ in range(int(rng.integers(0, 13))):
            prov.observe(obs)
            fr._record(obs)
            o = sim.observe(s)
            assert data.node_ids[int(s.node)] == obs.node_id and int(s.h) * 45.0 == obs.heading_deg
            assert int(s.n_views) == prov.belief.n_views
            assert float(o.phi_expected) == pytest.approx(
                phi_true(prov.probs(), env.cells, env.truth), rel=1e-3, abs=0.5)
            assert float(o.es_p1) == pytest.approx(stop.self_assessed_score(prov), rel=1e-3, abs=0.5)
            path = fr._path_to_unvisited(obs.node_id)
            assert (obs.neighbors[int(o.frontier)][0] == path[0]) if path else int(o.frontier) == -1
            assert int(o.mask[0, MOVE0:].sum()) == len(obs.neighbors)
            a = int(rng.choice(np.flatnonzero(o.mask[0].numpy())[1:]))
            act = {LEFT: Rotate(-45.0), RIGHT: Rotate(45.0)}.get(a) or Move(obs.neighbors[a - MOVE0][0])
            obs = env.step(act).obs
            sim.step(s, torch.tensor([a]))
        prov.observe(obs)
        o = sim.observe(s)
        assert tuple(env.cells[int(o.guess)]) == tuple(prov.guess())
        r = env.step(Commit(*prov.guess()))
        _, score = sim.exact_scores(s.truth, o.guess.numpy())
        assert score[0] == pytest.approx(r.info["score"])


def test_only_commit_is_legal_after_the_budget(data):
    sim = Sim(data, budget=1)
    s = sim.start(torch.tensor([0]), torch.tensor([0]))
    sim.step(s, torch.tensor([RIGHT]))
    assert sim.observe(s).mask[0].tolist() == [True] + [False] * (sim.n_actions - 1)
    with pytest.raises(ValueError):
        sim.step(s, torch.tensor([RIGHT]))


def test_policy_inputs_do_not_depend_on_the_truth(data):
    sim = Sim(data)
    s = sim.start(torch.tensor([0, 1]), torch.tensor([0, 3]))
    a = sim.observe(s)
    s.truth = torch.tensor([5, 6])
    b = sim.observe(s)
    for k, v in a.policy_inputs().items():
        assert torch.equal(v, b.policy_inputs()[k]), k
    assert not torch.equal(a.phi_expected, b.phi_expected)


def test_branch_samples(data):
    sim = Sim(data, budget=6)
    s = sim.start(torch.arange(6), torch.zeros(6, dtype=torch.long))
    before = s.view_sum.clone()
    acts, ret, prob, used = branch_samples(sim, ActorCritic(), s, PPOConfig(), torch.Generator().manual_seed(0))
    assert (acts[:, 0] == COMMIT).all() and ((acts[:, 1] == LEFT) | (acts[:, 1] == RIGHT)).all() and (acts[:, 2] >= MOVE0).all()
    assert torch.allclose(prob.sum(1), torch.ones(6), atol=1e-5)
    assert torch.allclose(ret[:, 0], sim.observe(s).phi_argmax / 1000)  # committing now is exact
    assert torch.equal(s.view_sum, before) and used >= 12  # forks leave the source states alone


@pytest.mark.parametrize("arm", ARMS)
def test_ppo_learns_to_stop_when_steps_are_expensive(data, arm):
    """At 2000 points per step on this toy world, exploring cannot pay for long: episodes get shorter."""
    torch.manual_seed(0)
    sim, net = Sim(data, budget=10), ActorCritic(width=32)
    rows = []
    node, h = torch.arange(8).repeat(4), torch.arange(32) % 8

    def ev(n):
        g = torch.Generator().manual_seed(0)
        from georl.tier_s.policy import sampler
        return {"steps": float(sim.run_episodes(sampler(n, g), node, h)["steps"].mean())}

    cfg = PPOConfig(arm=arm, cost_look=2000, cost_move=2000, total_steps=12_000, n_envs=64, horizon=16, minibatch=512,
                    forks=32, lr=3e-3)
    used = train(sim, net, cfg, data.loc_tensor(data.loc_ids), 0, ev, rows.append)
    assert used >= 12_000
    assert rows[-1]["steps"] < 0.5 * rows[0]["steps"]


def test_stack_memory_ignores_the_belief(data):
    sim, net = Sim(data, hist_len=4), ActorCritic("stack", 4, data.view_feats)
    s = sim.start(torch.tensor([0, 1]), torch.tensor([0, 3]))
    x = sim.observe(s).policy_inputs()
    y = {**x, "belief": torch.zeros_like(x["belief"])}
    assert torch.equal(net.logits(x), net.logits(y))
    assert x["hist"][0].tolist()[:3] == [-1, -1, -1] and int(x["hist"][0, 3]) == int(data.vrow[0, 0])


def test_mixture_interpolates_the_baseline_frontier():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "phase3"))
    try:
        from analyse import mixture
    finally:
        sys.path.pop(0)
    pts = [("a", 0.0, 100.0), ("dominated", 5.0, 90.0), ("b", 10.0, 200.0)]
    mix = dict(mixture(pts, 5.0))
    assert mix == pytest.approx({"a": 0.5, "b": 0.5})
    assert mixture(pts, 20.0) == [("b", 1.0)]


def test_minimum_step_confidence_stop_matches_the_real_policy(data):
    """`min_steps` in the simulator = `min_steps` in ConfidenceStop, episode by episode."""
    from georl.envs.wrappers import ForcedCommitWrapper
    from georl.tier_s.sim import confstop_policy

    sim, steps = Sim(data, budget=12), []
    for m, tau in ((0, 0.0), (3, 0.0), (3, 2500.0), (2, 9e9)):
        for ep in range(6):
            env = make_e2(data.world, 12)
            prov = BeliefGuessProvider(env.cells, decoder="argmax")
            pol = ConfidenceStop(FrontierExplorer(11, scan=1), tau, env.cells, min_steps=m)
            obs = env.reset(ep)
            g = data.gidx[(data.loc_index[env.location.loc_id], obs.node_id)]
            r = sim.run_episodes(confstop_policy(sim, tau, m), torch.tensor([g]), torch.tensor([int(obs.heading_deg // 45)]))
            wrapped = ForcedCommitWrapper(env, prov)
            wrapped._last_obs = obs
            n, done = 0, False
            prov.observe(obs)
            while not done:
                a = pol.act(obs, prov)
                n += not isinstance(a, Commit)
                res = wrapped.step(a)
                obs, done = res.obs, res.done
            assert int(r["steps"][0]) == n
            steps.append((m, tau, n))
    assert all(n == m for m, tau, n in steps if tau == 0)


def test_a_subset_world_gives_the_same_observations(data, world_dir):  # noqa: F811
    """Loading fewer locations must not change what a policy sees, given the training world's deg_norm."""
    loc = data.loc_ids[-1]
    sub = SimData(MapillaryWorld(world_dir, locations=[loc]), "cpu", deg_norm=data.deg_norm)
    assert len(sub.logp) < len(data.logp)
    node = next(iter(data.world.locations[loc].graph.nodes))
    obs = []
    for d in (data, sub):
        sim = Sim(d)
        s = sim.start(torch.tensor([d.gidx[(d.loc_index[loc], node)]]), torch.tensor([2]))
        sim.step(s, torch.tensor([RIGHT]))
        obs.append(sim.observe(s))
    k = min(o.cand.shape[1] for o in obs)
    assert torch.equal(obs[0].belief, obs[1].belief) and torch.equal(obs[0].glob, obs[1].glob)
    assert torch.equal(obs[0].cand[:, :k], obs[1].cand[:, :k])
