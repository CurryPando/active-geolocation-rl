"""Belief state B (PLAN.md §4): log-linear pooling over per-view evidence.

    log P_t(g) = (alpha / t**beta) * sum_i log p(g | v_i)  +  sum_j log p(text_j | g)  -  log Z

- beta = 0: product rule. Assumes independent views, so it collapses on correlated
  views from the same road.
- beta = 1: pure average. Stops accumulating evidence.
- beta in (0.5, 1): sublinear accumulation (H2 sweeps this).

Symbolic evidence (A2: OCR, language ID, gazetteer) is added unpooled, because it is
not a correlated re-view of the same scene.
"""

from __future__ import annotations

import numpy as np


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


class LogPoolBelief:
    def __init__(self, n_cells: int, alpha: float = 1.0, beta: float = 0.0, prior_logp: np.ndarray | None = None):
        self.n_cells, self.alpha, self.beta = n_cells, alpha, beta
        self.prior_logp = np.zeros(n_cells) if prior_logp is None else np.asarray(prior_logp, dtype=float)
        self.reset()

    def reset(self) -> None:
        self._view_sum = np.zeros(self.n_cells)
        self._symbolic_sum = np.zeros(self.n_cells)
        self.n_views = 0

    def add_view(self, loglik: np.ndarray) -> None:
        """Add one full-FOV view's cell log-scores. They are log-softmaxed, so raw logits are fine."""
        self._view_sum += _log_softmax(np.asarray(loglik, dtype=float))
        self.n_views += 1

    def add_symbolic(self, loglik: np.ndarray) -> None:
        self._symbolic_sum += np.asarray(loglik, dtype=float)

    def log_probs(self) -> np.ndarray:
        w = self.alpha / (self.n_views**self.beta) if self.n_views else 0.0
        return _log_softmax(self.prior_logp + w * self._view_sum + self._symbolic_sum)

    def probs(self) -> np.ndarray:
        return np.exp(self.log_probs())

    @property
    def view_sum(self) -> np.ndarray:
        """Sum of the log-softmaxed views added so far (read-only copy)."""
        return self._view_sum.copy()

    def entropy(self) -> float:
        """Diagnostic only. Never use it as a reward (geometry-blind and gameable, PLAN.md §2)."""
        lp = self.log_probs()
        return float(-(np.exp(lp) * lp).sum())
