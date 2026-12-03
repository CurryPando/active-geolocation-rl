"""ToyGraphEnv: a synthetic E2 world for testing the harness and debugging Tier-S RL without data.

A fixed set of candidate geocells is scattered over the globe. Each episode:

- picks a true cell and a *decoy* (lookalike) cell;
- builds a `grid x grid` street grid (4-connected, `spacing_m` apart) near the true
  cell, and starts the agent at the centre node;
- gives every (node, heading) view noisy cell log-likelihoods in
  `obs.features["cell_loglik"]`. Most views weakly favour both the true cell and
  the decoy. A fraction `clue_frac` of views away from the start carry a strong
  "clue" for the true cell, the toy stand-in for a readable sign.

So never-move is ambiguous, and moving pays off only if the agent finds a clue. That
is the structure H0 / H5 test. The numbers are synthetic and carry no meaning beyond
debugging.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from georl.envs.base import EpisodeEnv, Move, Observation, Rotate
from georl.geo import LatLon, offset_m

HEADINGS = (0.0, 90.0, 180.0, 270.0)
_DIRS = {(-1, 0): 0.0, (0, 1): 90.0, (1, 0): 180.0, (0, -1): 270.0}  # (drow, dcol) -> bearing; row 0 is north


class ToyGraphEnv(EpisodeEnv):
    def __init__(
        self,
        n_cells: int = 64,
        grid: int = 5,
        spacing_m: float = 20.0,
        step_budget: int = 8,
        clue_frac: float = 0.1,
        signal: float = 0.5,
        decoy_signal: float = 0.4,
        clue_signal: float = 4.0,
        noise: float = 1.0,
        cell_seed: int = 0,
    ):
        super().__init__(step_budget)
        if grid < 1 or n_cells < 2:
            raise ValueError("need grid >= 1 and n_cells >= 2")
        self.grid, self.spacing_m = grid, spacing_m
        self.clue_frac, self.signal, self.decoy_signal = clue_frac, signal, decoy_signal
        self.clue_signal, self.noise = clue_signal, noise
        rng = np.random.default_rng(cell_seed)
        lat = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(-55)), np.sin(np.radians(70)), n_cells)))
        lon = rng.uniform(-180.0, 180.0, n_cells)
        self.cells = np.stack([lat, lon], axis=1)  # (n_cells, 2) cell centres
        self.true_cell = -1
        self.decoy_cell = -1

    # ------------------------------------------------------------------ world
    def _reset_world(self, rng: np.random.Generator) -> LatLon:
        n = len(self.cells)
        self.true_cell, self.decoy_cell = (int(i) for i in rng.choice(n, size=2, replace=False))
        centre = self.cells[self.true_cell]
        # the true location is jittered within ~20 km of the cell centre
        origin = offset_m(centre, rng.uniform(-2e4, 2e4), rng.uniform(-2e4, 2e4))
        g = self.grid
        mid = g // 2
        self._pos = {
            (r, c): offset_m(origin, (mid - r) * self.spacing_m, (c - mid) * self.spacing_m)
            for r in range(g)
            for c in range(g)
        }
        ev = self.noise * rng.standard_normal((g, g, len(HEADINGS), n))
        ev[..., self.true_cell] += self.signal
        ev[..., self.decoy_cell] += self.decoy_signal
        clue = rng.random((g, g, len(HEADINGS))) < self.clue_frac
        clue[mid, mid, :] = False  # no free clue at the start
        ev[..., self.true_cell] += np.where(clue, self.clue_signal, 0.0)
        self._evidence, self._clue = ev, clue
        self._rc, self._h = (mid, mid), 0
        return self._pos[(mid, mid)]

    def _apply(self, action: Any) -> dict[str, Any]:
        if isinstance(action, Rotate):
            self._h = (self._h + int(round(action.delta_deg / 90.0))) % len(HEADINGS)
            return {}
        if isinstance(action, Move):
            for nid, _ in self._neighbors():
                if nid == action.neighbor_id:
                    self._rc = _parse(nid)
                    return {}
            return {"error": f"{action.neighbor_id} is not adjacent"}
        return {}

    def _observe(self) -> Observation:
        r, c = self._rc
        return Observation(
            node_id=_node_id(r, c),
            heading_deg=HEADINGS[self._h],
            step=0,
            steps_remaining=0,
            must_commit=False,
            neighbors=tuple(self._neighbors()),
            features={"cell_loglik": self._evidence[r, c, self._h].copy()},
        )

    # --------------------------------------------------------------- helpers
    def _neighbors(self) -> list[tuple[str, float]]:
        r, c = self._rc
        out = []
        for (dr, dc), bearing in _DIRS.items():
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.grid and 0 <= cc < self.grid:
                out.append((_node_id(rr, cc), bearing))
        return out

    def clue_views(self) -> list[tuple[str, float]]:
        """PRIVILEGED: (node_id, heading) of every clue view, for oracle policies and tests."""
        idx = np.argwhere(self._clue)
        return [(_node_id(int(r), int(c)), HEADINGS[int(h)]) for r, c, h in idx]


def _node_id(r: int, c: int) -> str:
    return f"r{r}c{c}"


def _parse(node_id: str) -> tuple[int, int]:
    r, c = node_id[1:].split("c")
    return int(r), int(c)
