"""Exploring baselines for E1 / E2 (PLAN.md §5, H0a).

- `FrontierExplorer` (non-privileged): scan `scan` headings at each new node, then
  walk to the nearest unvisited node it knows of; commit after `n_steps` steps.
- `ConfidenceStop` (non-privileged): wraps an explorer and commits early once the
  belief's *self-assessed* expected score reaches `tau`.
- `OracleExplorer` (PRIVILEGED, uses the truth and every cached view): plans to the
  reachable unseen view with the best true-score gain per step. It is greedy, so its
  score is a lower bound on what perfect navigation could reach.

Headings are assumed evenly spaced (`n_headings`, 8 = 45°), matching the Mapillary envs.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from georl.envs.base import Action, Commit, Move, Observation, Rotate
from georl.envs.wrappers import GuessProvider
from georl.geo import haversine_km
from georl.rewards.score import geoguessr_score


def _hidx(heading: float, n: int) -> int:
    return int(round(heading / (360.0 / n))) % n


def _rot_steps(a: int, b: int, n: int) -> int:
    d = (b - a) % n
    return min(d, n - d)


def _rot_action(a: int, b: int, n: int) -> Rotate:
    d = (b - a) % n
    return Rotate(360.0 / n if d <= n - d else -360.0 / n)


def _log_softmax_rows(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


class FrontierExplorer:
    """Systematic explorer using only what it has observed (no map, no truth)."""

    def __init__(self, n_steps: int, scan: int = 8, n_headings: int = 8):
        if not 1 <= scan <= n_headings:
            raise ValueError("scan must be in [1, n_headings]")
        self.n_steps, self.scan, self.n = n_steps, scan, n_headings
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        self.adj: dict[str, dict[str, float]] = {}
        self.seen: dict[str, set[int]] = {}

    def act(self, obs: Observation, belief: GuessProvider) -> Action:
        self._record(obs)
        if obs.must_commit or obs.step >= self.n_steps:
            return Commit(*belief.guess())
        return self.explore(obs) or Commit(*belief.guess())

    def _record(self, obs: Observation) -> None:
        self.adj.setdefault(obs.node_id, {}).update(dict(obs.neighbors))
        for nid, brg in obs.neighbors:
            self.adj.setdefault(nid, {})
        self.seen.setdefault(obs.node_id, set()).add(_hidx(obs.heading_deg, self.n))

    def explore(self, obs: Observation) -> Action | None:
        """Next exploring action, or None when there is nothing left to see."""
        here = self.seen[obs.node_id]
        if len(here) < self.scan:
            return Rotate(360.0 / self.n)
        path = self._path_to_unvisited(obs.node_id)
        if path:
            return Move(path[0])
        if len(here) < self.n:  # nowhere new to go (E1, or graph exhausted): finish the scan
            return Rotate(360.0 / self.n)
        return None

    def _path_to_unvisited(self, start: str) -> list[str]:
        parent = {start: None}
        q = deque([start])
        while q:
            u = q.popleft()
            if u != start and u not in self.seen:
                path = []
                while u != start:
                    path.append(u)
                    u = parent[u]
                return path[::-1]
            for v in self.adj.get(u, {}):
                if v not in parent:
                    parent[v] = u
                    q.append(v)
        return []


class ConfidenceStop:
    """Commit once E_{g~P}[S(guess, g)] >= tau under a tempered belief P = softmax(α/n^β · Σ views),
    but not before `min_steps` steps."""

    def __init__(self, inner: FrontierExplorer, tau: float, cells: np.ndarray, alpha: float = 0.45, beta: float = 0.75,
                 min_steps: int = 0):
        self.inner, self.tau, self.min_steps = inner, tau, min_steps
        self.cells = np.asarray(cells, dtype=float)
        self.alpha, self.beta = alpha, beta

    def reset(self, seed: int | None = None) -> None:
        self.inner.reset(seed)

    def self_assessed_score(self, belief: Any) -> float:
        b = belief.belief
        if b.n_views == 0:
            return 0.0
        z = (self.alpha / b.n_views**self.beta) * b.view_sum
        p = np.exp(z - z.max())
        p /= p.sum()
        g = belief.guess()
        return float(p @ geoguessr_score(haversine_km(g[0], g[1], self.cells[:, 0], self.cells[:, 1])))

    def act(self, obs: Observation, belief: GuessProvider) -> Action:
        if obs.step >= self.min_steps and self.self_assessed_score(belief) >= self.tau:
            self.inner._record(obs)
            return Commit(*belief.guess())
        return self.inner.act(obs, belief)


class OracleExplorer:
    """PRIVILEGED greedy planner over the env's true location and cached views.

    At each replan it scores every unseen (node, heading) reachable within the
    remaining steps by the argmax-decoded true score after adding that one view.
    It goes for the best gain per step (moves along a shortest path, then turns).
    If no single view raises the decoded score, it uses the smooth expected score
    under a tempered belief to keep moving the belief toward the truth, and commits
    when nothing helps. Views passed on the way are observed but not planned for.
    """

    def __init__(self, env: Any, alpha: float = 0.45, beta: float = 0.75, min_expected_gain: float = 1.0):
        self.env, self.alpha, self.beta = env, alpha, beta
        self.min_expected_gain = min_expected_gain
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        self.plan: list[Action] = []
        self.seen: set[tuple[str, int]] = set()
        self.view_sum: np.ndarray | None = None
        self.n_views = 0
        self._truth_scores: np.ndarray | None = None
        self.planned_gain = 0.0

    def _observe(self, obs: Observation) -> None:
        n = len(self.env.location.headings)
        key = (obs.node_id, _hidx(obs.heading_deg, n))
        if key in self.seen:
            return
        self.seen.add(key)
        lp = obs.features.get("cell_loglik")
        if lp is not None:
            lp = _log_softmax_rows(np.asarray(lp, dtype=float)[None])[0]
            self.view_sum = lp if self.view_sum is None else self.view_sum + lp
            self.n_views += 1

    def act(self, obs: Observation, belief: GuessProvider) -> Action:
        env = self.env
        if self._truth_scores is None:
            t = env.truth
            c = env.cells
            self._truth_scores = geoguessr_score(haversine_km(t.lat, t.lon, c[:, 0], c[:, 1]))
        self._observe(obs)
        if obs.must_commit:
            return Commit(*belief.guess())
        if not self.plan:
            self.plan = self._replan(obs)
        if not self.plan:
            return Commit(*belief.guess())
        return self.plan.pop(0)

    def _scores(self, sums: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        """(decoded true score, expected true score) for each row of pooled view sums."""
        s = self._truth_scores
        decoded = s[np.argmax(sums, axis=-1)]
        z = (self.alpha / max(n, 1) ** self.beta) * sums
        p = np.exp(z - z.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        return decoded, p @ s

    def _replan(self, obs: Observation) -> list[Action]:
        env, loc = self.env, self.env.location
        n = len(loc.headings)
        g = loc.graph
        h0 = _hidx(obs.heading_deg, n)
        # BFS over the true graph (E1: the start node only)
        hops, parent, arrive = {obs.node_id: 0}, {obs.node_id: None}, {obs.node_id: h0}
        if env.allow_move:
            q = deque([obs.node_id])
            while q:
                u = q.popleft()
                for v, brg in g.edges.get(u, {}).items():
                    if v not in hops:
                        hops[v], parent[v] = hops[u] + 1, u
                        arrive[v] = int(np.argmin(np.abs((np.asarray(loc.headings) - brg + 180) % 360 - 180)))
                        q.append(v)
        budget = obs.steps_remaining
        cands, costs, vids = [], [], []
        for node, k in hops.items():
            if k > budget:
                continue
            for h in range(n):
                if (node, h) in self.seen:
                    continue
                cost = k + _rot_steps(arrive[node], h, n)
                if 0 < cost <= budget:
                    cands.append((node, h))
                    costs.append(cost)
                    vids.append(env.node_view_ids(node)[h])
        if not cands or self.view_sum is None:
            return []
        lp = np.stack([env.view_logp(v) for v in vids]).astype(float)
        sums = self.view_sum[None] + _log_softmax_rows(lp)
        now_dec, now_exp = self._scores(self.view_sum[None], self.n_views)
        dec, exp = self._scores(sums, self.n_views + 1)
        costs = np.asarray(costs, dtype=float)
        gain = (dec - now_dec[0]) / costs
        if gain.max() <= 0:
            gain = (exp - now_exp[0]) / costs
            if (gain * costs).max() < self.min_expected_gain:
                return []
        i = int(np.argmax(gain))
        self.planned_gain = float(gain[i] * costs[i])
        node, h = cands[i]
        path = []
        u = node
        while parent[u] is not None:
            path.append(u)
            u = parent[u]
        actions: list[Action] = [Move(v) for v in path[::-1]]
        cur = arrive[node] if path else h0
        while cur != h:
            a = _rot_action(cur, h, n)
            actions.append(a)
            cur = (cur + (1 if a.delta_deg > 0 else -1)) % n
        return actions
