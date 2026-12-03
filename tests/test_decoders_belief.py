import numpy as np
import pytest

from georl.decoders import argmax_decode, expected_score_decode, expected_scores
from georl.envs.base import Observation
from georl.perception import BeliefGuessProvider, LogPoolBelief


def test_expected_score_hedges_between_nearby_modes():
    # two modes 4 degrees apart (~445 km) with a cell between them: hedging wins
    cells = np.array([[0.0, 0.0], [0.0, 4.0], [0.0, 2.0]])
    probs = np.array([0.4, 0.4, 0.2])
    assert argmax_decode(probs, cells) == (0.0, 0.0)
    assert expected_score_decode(probs, cells) == (0.0, 2.0)


def test_expected_score_does_not_hedge_between_far_modes():
    # Brazil-vs-Australia-like split: the midpoint is worthless, so pick a mode
    cells = np.array([[0.0, 0.0], [0.0, 60.0], [0.0, 30.0]])
    probs = np.array([0.45, 0.45, 0.10])
    assert expected_score_decode(probs, cells) == (0.0, 0.0)
    es = expected_scores(probs, cells, cells)
    assert es[0] > es[2]


def test_decoder_shape_check():
    with pytest.raises(ValueError):
        argmax_decode([0.5, 0.5], [[0, 0]])


def test_logpool_beta_limits():
    a, b = np.log([0.7, 0.2, 0.1]), np.log([0.6, 0.3, 0.1])
    prod = LogPoolBelief(3, beta=0.0)
    avg = LogPoolBelief(3, beta=1.0)
    for bel in (prod, avg):
        bel.add_view(a)
        bel.add_view(b)
        assert bel.probs().sum() == pytest.approx(1.0)
    expect_prod = np.array([0.7 * 0.6, 0.2 * 0.3, 0.1 * 0.1])
    np.testing.assert_allclose(prod.probs(), expect_prod / expect_prod.sum())
    expect_avg = np.sqrt(expect_prod)
    np.testing.assert_allclose(avg.probs(), expect_avg / expect_avg.sum())
    # repeated identical views: the product collapses, the average does not
    for _ in range(20):
        prod.add_view(a)
        avg.add_view(a)
    assert prod.probs()[0] > 0.99 and avg.probs()[0] < 0.9


def _obs(node="n", heading=0.0, zoom=1.0, loglik=None):
    feats = {} if loglik is None else {"cell_loglik": np.asarray(loglik, dtype=float)}
    return Observation(node, heading, 0, 0, False, zoom=zoom, features=feats)


def test_provider_gates_zoom_and_dedupes_revisits():
    cells = np.array([[0.0, 0.0], [0.0, 60.0]])
    p = BeliefGuessProvider(cells, decoder="argmax")
    p.observe(_obs(loglik=[0.0, 2.0]))
    p.observe(_obs(loglik=[0.0, 2.0]))  # same view again: ignored
    p.observe(_obs(heading=90.0, zoom=2.0, loglik=[9.0, 0.0]))  # zoomed: not fed to the visual belief
    assert p.belief.n_views == 1
    assert p.guess() == (0.0, 60.0)
    p.reset()
    assert p.belief.n_views == 0
