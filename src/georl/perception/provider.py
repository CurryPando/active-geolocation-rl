"""BeliefGuessProvider: belief B + decoder D packaged as a GuessProvider.

It reads per-view cell scores from `obs.features[feature_key]`. Two gates apply:

- Full-FOV gating: only views with zoom == 1 update the belief. Zoomed crops are out
  of distribution for the perception encoder, so they go to the symbolic channel A2.
- Revisit dedup: a view that has already been seen is not counted again.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from georl.decoders import argmax_decode, expected_score_decode
from georl.envs.base import Observation
from georl.geo import LatLon
from georl.perception.belief import LogPoolBelief


class BeliefGuessProvider:
    def __init__(
        self,
        cells: np.ndarray,
        alpha: float = 1.0,
        beta: float = 0.0,
        decoder: Literal["expected_score", "argmax"] = "expected_score",
        feature_key: str = "cell_loglik",
        symbolic_key: str = "symbolic_loglik",
    ):
        self.cells = np.asarray(cells, dtype=float)
        self.belief = LogPoolBelief(len(self.cells), alpha=alpha, beta=beta)
        self.decoder = decoder
        self.feature_key, self.symbolic_key = feature_key, symbolic_key
        self._seen: set = set()

    def reset(self) -> None:
        self.belief.reset()
        self._seen.clear()

    def observe(self, obs: Observation) -> None:
        if obs.view_key in self._seen:
            return
        self._seen.add(obs.view_key)
        if obs.zoom == 1.0 and self.feature_key in obs.features:
            self.belief.add_view(obs.features[self.feature_key])
        if self.symbolic_key in obs.features:
            self.belief.add_symbolic(obs.features[self.symbolic_key])

    def probs(self) -> np.ndarray:
        return self.belief.probs()

    def guess(self) -> LatLon:
        p = self.belief.probs()
        if self.decoder == "argmax":
            return argmax_decode(p, self.cells)
        return expected_score_decode(p, self.cells)
