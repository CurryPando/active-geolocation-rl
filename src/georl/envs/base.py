"""Shared environment API and episode rules for E0 / E1 / E2 (PLAN.md §6).

Episode rules mirror GeoGuesser Bench, so raw numbers are comparable:

- Every non-commit action consumes one step.
- After `step_budget` steps the agent gets one *final answer turn*
  (`obs.must_commit`). Anything other than a Commit there ends the episode as a
  timeout.
- Timeouts, abstentions and unparseable final answers score 0. There is no
  auto-submit. That is `ForcedCommitWrapper`'s job (see wrappers.py).
- An `Invalid` action before the final turn wastes a step but does not end the episode.

The terminal reward is the GeoGuessr score in points. Shaping is applied outside the env.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Union

import numpy as np

from georl.geo import LatLon
from georl.rewards.score import WORLD_DIAGONAL_KM, score_guess


# ---------------------------------------------------------------- actions ---
@dataclass(frozen=True)
class Commit:
    """Tier 0: submit explicit coordinates (commit(lat, lon))."""

    lat: float
    lon: float


@dataclass(frozen=True)
class CommitDecoder:
    """Tier 0: commit(decoder_D). Resolved agent-side by ForcedCommitWrapper, never by the env."""


@dataclass(frozen=True)
class Rotate:
    """Tier 1: turn the camera by delta_deg (positive = clockwise)."""

    delta_deg: float


@dataclass(frozen=True)
class Zoom:
    """Tier 1: set the zoom level (1.0 = full field of view)."""

    level: float


@dataclass(frozen=True)
class ReadText:
    """Tier 1: run text reading on the current view."""


@dataclass(frozen=True)
class Move:
    """Tier 2: move to an adjacent pano node."""

    neighbor_id: str


@dataclass(frozen=True)
class Abstain:
    """'I do not know.' Scores 0 under benchmark rules."""


@dataclass(frozen=True)
class Invalid:
    """A policy output that could not be parsed into an action."""

    raw: str = ""


Action = Union[Commit, CommitDecoder, Rotate, Zoom, ReadText, Move, Abstain, Invalid]
Outcome = Literal["commit", "timeout", "abstain", "invalid"]


# ------------------------------------------------------------ observations ---
@dataclass
class Observation:
    node_id: str
    heading_deg: float
    step: int  # steps used so far
    steps_remaining: int
    must_commit: bool  # final answer turn: anything but Commit ends as a timeout
    neighbors: tuple[tuple[str, float], ...] = ()  # (node_id, bearing_deg) reachable by Move
    zoom: float = 1.0
    image: Any = None  # raw pixels, when the env serves them
    features: dict[str, Any] = field(default_factory=dict)  # cached perception outputs etc.

    @property
    def view_key(self) -> tuple[str, int, float]:
        """Identity of the current view, used to avoid double-counting revisits in the belief."""
        return (self.node_id, int(round(self.heading_deg)) % 360, round(self.zoom, 3))


@dataclass
class StepResult:
    obs: Observation
    reward: float
    done: bool
    info: dict[str, Any]


# --------------------------------------------------------------- base env ---
class EpisodeEnv(ABC):
    """Implements budget / final-turn / scoring rules. Subclasses provide the world."""

    supported_actions: tuple[type, ...] = (Commit, Abstain, Invalid, Rotate, Move)

    def __init__(self, step_budget: int, map_diagonal_km: float = WORLD_DIAGONAL_KM):
        if step_budget < 0:
            raise ValueError("step_budget must be >= 0")
        self.step_budget = step_budget
        self.map_diagonal_km = map_diagonal_km
        self._truth: LatLon | None = None
        self._step = 0
        self._done = True

    # -- subclass hooks
    @abstractmethod
    def _reset_world(self, rng: np.random.Generator) -> LatLon:
        """Set up a new episode and return the true location (the start pano's location)."""

    @abstractmethod
    def _apply(self, action: Action) -> dict[str, Any]:
        """Apply a non-terminal action (Rotate / Zoom / Move / ReadText). Return info."""

    @abstractmethod
    def _observe(self) -> Observation:
        """Build the observation for the current state (step fields are filled in by the base)."""

    # -- public API
    @property
    def truth(self) -> LatLon:
        """PRIVILEGED: the true location. Only for scoring, oracles and Phi_true."""
        if self._truth is None:
            raise RuntimeError("call reset() first")
        return self._truth

    def reset(self, seed: int | None = None) -> Observation:
        self._truth = LatLon(*self._reset_world(np.random.default_rng(seed)))
        self._step = 0
        self._done = False
        return self._obs()

    def step(self, action: Action) -> StepResult:
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        if isinstance(action, CommitDecoder):
            raise TypeError("CommitDecoder must be resolved agent-side (wrap the env in ForcedCommitWrapper)")
        if isinstance(action, Commit):
            return self._finish("commit", LatLon(action.lat, action.lon))
        if isinstance(action, Abstain):
            return self._finish("abstain")
        final_turn = self._step >= self.step_budget
        valid = isinstance(action, self.supported_actions) and not isinstance(action, Invalid)
        if final_turn:
            return self._finish("timeout" if valid else "invalid")
        info: dict[str, Any] = {}
        if valid:
            info = self._apply(action) or {}
        else:
            info["error"] = f"invalid action: {action!r}"
        self._step += 1
        return StepResult(self._obs(), 0.0, False, info)

    # -- helpers
    def _obs(self) -> Observation:
        obs = self._observe()
        obs.step = self._step
        obs.steps_remaining = max(self.step_budget - self._step, 0)
        obs.must_commit = self._step >= self.step_budget
        return obs

    def _finish(self, outcome: Outcome, guess: LatLon | None = None) -> StepResult:
        self._done = True
        distance_km, score = (score_guess(guess, self.truth, self.map_diagonal_km) if guess is not None else (None, 0.0))
        info = {
            "outcome": outcome,
            "guess": guess,
            "truth": self.truth,
            "distance_km": distance_km,
            "score": score,
            "steps": self._step,
        }
        return StepResult(self._obs(), score, True, info)
