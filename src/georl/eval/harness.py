"""Episode runner. The single place where observations are fed into the GuessProvider."""

from __future__ import annotations

import csv
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from georl.envs.wrappers import ForcedCommitWrapper, GuessProvider
from georl.policies.baselines import Policy

MAX_ITER = 10_000  # safety net; envs always terminate on the final-answer turn


@dataclass
class EpisodeRecord:
    seed: int | None
    outcome: str  # commit | timeout | abstain | invalid (after any forcing)
    forced_reason: str | None  # why ForcedCommitWrapper stepped in, if it did
    score: float  # forced-commit score (headline)
    raw_score: float  # benchmark-rules score
    distance_km: float | None
    guess_lat: float | None
    guess_lon: float | None
    truth_lat: float
    truth_lon: float
    steps: int
    actions: str  # space-separated action types, for quick inspection


def run_episode(
    env: Any, policy: Policy, provider: GuessProvider, seed: int | None = None, forced_commit: bool = True
) -> EpisodeRecord:
    e = ForcedCommitWrapper(env, provider) if forced_commit else env
    provider.reset()
    policy.reset(seed)
    obs = e.reset(seed)
    provider.observe(obs)
    actions: list[str] = []
    for _ in range(MAX_ITER):
        action = policy.act(obs, provider)
        actions.append(type(action).__name__)
        res = e.step(action)
        obs = res.obs
        if res.done:
            break
        provider.observe(obs)
    else:
        raise RuntimeError("episode did not terminate")

    info = res.info
    guess = info["guess"]
    return EpisodeRecord(
        seed=seed,
        outcome=info["outcome"],
        forced_reason=info.get("forced_reason"),
        score=info["score"],
        raw_score=info.get("raw_score", info["score"]),
        distance_km=info["distance_km"],
        guess_lat=None if guess is None else guess.lat,
        guess_lon=None if guess is None else guess.lon,
        truth_lat=info["truth"].lat,
        truth_lon=info["truth"].lon,
        steps=info["steps"],
        actions=" ".join(actions),
    )


def run_episodes(
    env: Any, policy: Policy, provider: GuessProvider, seeds: Iterable[int], forced_commit: bool = True
) -> list[EpisodeRecord]:
    return [run_episode(env, policy, provider, s, forced_commit) for s in seeds]


def save_records_csv(records: list[EpisodeRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [f.name for f in dataclasses.fields(EpisodeRecord)]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow(dataclasses.asdict(r))
