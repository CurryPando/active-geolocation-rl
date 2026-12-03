import numpy as np
import pytest

from georl.envs import (
    Abstain,
    Commit,
    CommitDecoder,
    ForcedCommitWrapper,
    Invalid,
    Move,
    Rotate,
    ToyGraphEnv,
)
from georl.eval import paired_bootstrap_diff, run_episode, run_episodes, save_records_csv, summarize
from georl.perception import BeliefGuessProvider
from georl.policies import NeverMove, RandomWalk


class AbstainPolicy:
    def reset(self, seed=None):
        pass

    def act(self, obs, belief):
        return Abstain()


class GarbagePolicy:
    def reset(self, seed=None):
        pass

    def act(self, obs, belief):
        return Invalid("lol")


class DecoderCommitPolicy:
    def reset(self, seed=None):
        pass

    def act(self, obs, belief):
        return CommitDecoder()


@pytest.fixture
def env():
    return ToyGraphEnv(step_budget=4)


@pytest.fixture
def provider(env):
    return BeliefGuessProvider(env.cells)


def test_raw_rules_budget_final_turn_and_timeout(env):
    obs = env.reset(0)
    assert obs.step == 0 and obs.steps_remaining == 4 and not obs.must_commit
    for i in range(4):
        res = env.step(Rotate(90))
        assert not res.done
    assert res.obs.must_commit and res.obs.steps_remaining == 0
    res = env.step(Rotate(90))  # anything but Commit on the final turn
    assert res.done and res.info["outcome"] == "timeout" and res.info["score"] == 0.0
    with pytest.raises(RuntimeError):
        env.step(Rotate(90))


def test_invalid_mid_episode_wastes_a_step_but_continues(env):
    env.reset(0)
    res = env.step(Invalid("??"))
    assert not res.done and "error" in res.info and res.obs.step == 1


def test_commit_scores_and_unresolved_commit_decoder_raises(env):
    env.reset(1)
    t = env.truth
    res = env.step(Commit(t.lat, t.lon))
    assert res.done and res.info["score"] == pytest.approx(5000.0) and res.reward == res.info["score"]
    env.reset(1)
    with pytest.raises(TypeError):
        env.step(CommitDecoder())


def test_toy_moves_and_rotations(env):
    obs = env.reset(3)
    assert obs.node_id == "r2c2" and len(obs.neighbors) == 4
    nid, bearing = obs.neighbors[0]
    res = env.step(Move(nid))
    assert res.obs.node_id == nid
    res = env.step(Rotate(90))
    assert res.obs.heading_deg == 90.0
    res = env.step(Move("r9c9"))
    assert "error" in res.info


@pytest.mark.parametrize(
    "policy,reason",
    [
        (RandomWalk(n_steps=None, commit_on_final_turn=False), "timeout"),
        (AbstainPolicy(), "abstain"),
        (GarbagePolicy(), "invalid"),
    ],
)
def test_forced_commit_wrapper_converts_zero_outcomes(env, provider, policy, reason):
    raw = run_episode(env, policy, provider, seed=5, forced_commit=False)
    assert raw.score == 0.0 and raw.raw_score == 0.0 and raw.forced_reason is None
    forced = run_episode(env, policy, provider, seed=5, forced_commit=True)
    assert forced.forced_reason == reason
    assert forced.outcome == "commit" and forced.score > 0.0 and forced.raw_score == 0.0


def test_commit_decoder_is_a_legit_commit(env, provider):
    rec = run_episode(env, DecoderCommitPolicy(), provider, seed=2)
    assert rec.forced_reason is None and rec.score == rec.raw_score > 0.0


def test_wrapper_passthrough(env, provider):
    w = ForcedCommitWrapper(env, provider)
    w.reset(0)
    assert w.truth == env.truth and w.step_budget == 4


def test_harness_end_to_end_and_metrics(tmp_path):
    env = ToyGraphEnv(step_budget=8, clue_frac=0.3)
    provider = BeliefGuessProvider(env.cells)
    seeds = range(40)
    never = run_episodes(env, NeverMove(), provider, seeds)
    walk = run_episodes(env, RandomWalk(n_steps=8), provider, seeds)
    s = summarize(walk)
    assert s["n"] == 40 and 0 <= s["score_mean"] <= 5000
    assert s["score_ci95"][0] <= s["score_mean"] <= s["score_ci95"][1]
    assert all(0 <= s[f"acc@{t}km"] <= 1 for t in (1, 25, 200, 750, 2500))
    assert summarize(never)["steps_mean"] == 0
    est, lo, hi = paired_bootstrap_diff([r.score for r in walk], [r.score for r in never])
    assert lo <= est <= hi
    save_records_csv(walk, tmp_path / "walk.csv")
    assert (tmp_path / "walk.csv").read_text().count("\n") == 41


def test_toy_has_headroom_from_clues():
    """Sanity check of the toy world itself: seeing a clue view helps an oracle-ish belief."""
    env = ToyGraphEnv(step_budget=8, clue_frac=0.3)
    gains = []
    for seed in range(30):
        env.reset(seed)
        provider = BeliefGuessProvider(env.cells)
        start = env._observe()
        provider.observe(start)
        before = provider.probs()[env.true_cell]
        clues = env.clue_views()
        if not clues:
            continue
        r, c = (int(x) for x in clues[0][0][1:].split("c"))
        h = [0.0, 90.0, 180.0, 270.0].index(clues[0][1])
        provider.belief.add_view(env._evidence[r, c, h])
        gains.append(provider.probs()[env.true_cell] - before)
    assert np.mean(gains) > 0.2
