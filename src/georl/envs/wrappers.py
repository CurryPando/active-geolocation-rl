"""Forced-commit wrapper (PLAN.md §5, review point 1).

Under benchmark rules, timeouts, abstentions and unparseable final answers score 0.
That lets an RL agent look much better just by learning not to time out. This
wrapper turns each of those into a commit of decoder D's current guess, for every
policy (baselines, untrained VLMs and RL agents alike). It records why it stepped
in, so one run gives both numbers:

- `info["score"]`: forced-commit score (our headline numbers)
- `info["raw_score"]`: benchmark-rules score (0 whenever the wrapper had to step in)

It also resolves `CommitDecoder` (the commit(decoder_D) action) into coordinates.
That is a legitimate commit, not a forced one.

The wrapper only *reads* the GuessProvider. Feeding observations into it is the
caller's job (see eval.harness.run_episode), so it is updated in exactly one place.
"""

from __future__ import annotations

from typing import Any, Protocol

from georl.envs.base import Abstain, Action, Commit, CommitDecoder, Invalid, Observation, StepResult
from georl.geo import LatLon


class GuessProvider(Protocol):
    """Anything that can turn the observations so far into a best guess (usually belief + decoder D)."""

    def reset(self) -> None: ...

    def observe(self, obs: Observation) -> None: ...

    def guess(self) -> LatLon: ...


class ForcedCommitWrapper:
    def __init__(self, env: Any, provider: GuessProvider):
        self.env = env
        self.provider = provider
        self._last_obs: Observation | None = None

    def __getattr__(self, name: str) -> Any:  # pass through truth, step_budget, cells, ...
        return getattr(self.env, name)

    def reset(self, seed: int | None = None) -> Observation:
        self._last_obs = self.env.reset(seed)
        return self._last_obs

    def step(self, action: Action) -> StepResult:
        if self._last_obs is None:
            raise RuntimeError("call reset() first")
        reason = None
        if isinstance(action, CommitDecoder):
            action = Commit(*self.provider.guess())
        elif isinstance(action, Abstain):
            reason = "abstain"
        elif self._last_obs.must_commit and not isinstance(action, Commit):
            reason = "invalid" if isinstance(action, Invalid) else "timeout"
        if reason is not None:
            action = Commit(*self.provider.guess())

        result = self.env.step(action)
        if result.done:
            result.info["forced_reason"] = reason
            result.info["raw_score"] = 0.0 if reason is not None else result.info["score"]
        self._last_obs = result.obs
        return result
