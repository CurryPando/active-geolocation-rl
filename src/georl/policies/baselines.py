"""Non-learned baseline policies (PLAN.md §5).

A policy sees the observation and a read-only GuessProvider (the belief + decoder D)
and returns an Action. The harness, not the policy, feeds observations into the provider.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from georl.envs.base import Action, Commit, Move, Observation, Rotate
from georl.envs.wrappers import GuessProvider


class Policy(Protocol):
    def reset(self, seed: int | None = None) -> None: ...

    def act(self, obs: Observation, belief: GuessProvider) -> Action: ...


class NeverMove:
    """Commit decoder D's guess from the very first view (E0 behaviour in any env)."""

    def reset(self, seed: int | None = None) -> None:
        pass

    def act(self, obs: Observation, belief: GuessProvider) -> Action:
        return Commit(*belief.guess())


class RandomWalk:
    """Take `n_steps` random rotate/move actions, then commit.

    With `commit_on_final_turn=False` and `n_steps=None` it never commits, which is
    useful for checking timeout handling.
    """

    def __init__(self, n_steps: int | None = None, move_prob: float = 0.5, commit_on_final_turn: bool = True):
        self.n_steps, self.move_prob, self.commit_on_final_turn = n_steps, move_prob, commit_on_final_turn
        self._rng = np.random.default_rng()

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, obs: Observation, belief: GuessProvider) -> Action:
        done_walking = self.n_steps is not None and obs.step >= self.n_steps
        if done_walking or (obs.must_commit and self.commit_on_final_turn):
            return Commit(*belief.guess())
        if obs.neighbors and self._rng.random() < self.move_prob:
            nid, _ = obs.neighbors[int(self._rng.integers(len(obs.neighbors)))]
            return Move(nid)
        return Rotate(float(self._rng.choice([-90.0, 90.0])))


class LookAround:
    """E1 baseline: rotate through all `n_headings` headings once, then commit decoder D's guess.

    With 8 headings at 45° that is 7 Rotate steps, then a Commit.
    """

    def __init__(self, n_headings: int = 8):
        self.n_headings = n_headings

    def reset(self, seed: int | None = None) -> None:
        pass

    def act(self, obs: Observation, belief: GuessProvider) -> Action:
        if obs.must_commit or obs.step >= self.n_headings - 1:
            return Commit(*belief.guess())
        return Rotate(360.0 / self.n_headings)
