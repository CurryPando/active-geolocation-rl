import math

import numpy as np
import pytest

from georl.geo import geodesic_km, haversine_km, initial_bearing_deg, offset_m, pairwise_haversine_km
from georl.rewards import MAX_SCORE, WORLD_DIAGONAL_KM, geoguessr_score, score_guess
from georl.rewards.shaping import phi_true, shaped_reward

PARIS, LONDON = (48.8566, 2.3522), (51.5074, -0.1278)


def test_score_endpoints_and_decay_constant():
    assert geoguessr_score(0.0) == MAX_SCORE
    assert WORLD_DIAGONAL_KM == pytest.approx(14916.862)
    # decay constant D/10 = 1491.686 km -> score 5000/e
    assert geoguessr_score(1491.6862) == pytest.approx(MAX_SCORE / math.e, rel=1e-6)
    assert geoguessr_score(20_000) < 10


def test_score_vectorised_and_rejects_negative():
    s = geoguessr_score(np.array([0.0, 100.0, 1000.0]))
    assert s.shape == (3,) and np.all(np.diff(s) < 0)
    with pytest.raises(ValueError):
        geoguessr_score(-1.0)


def test_geodesic_vs_haversine_paris_london():
    g = geodesic_km(PARIS, LONDON)
    assert 340 < g < 347
    assert haversine_km(*PARIS, *LONDON) == pytest.approx(g, rel=5e-3)
    d, s = score_guess(PARIS, LONDON)
    assert d == pytest.approx(g) and s == pytest.approx(geoguessr_score(g))


def test_pairwise_and_bearing_and_offset():
    m = pairwise_haversine_km([PARIS, LONDON], [PARIS, LONDON])
    assert m.shape == (2, 2) and m[0, 0] == pytest.approx(0, abs=1e-9) and m[0, 1] == pytest.approx(m[1, 0])
    assert initial_bearing_deg((0, 0), (1, 0)) == pytest.approx(0, abs=1e-6)
    assert initial_bearing_deg((0, 0), (0, 1)) == pytest.approx(90, abs=1e-6)
    p = offset_m(PARIS, 100.0, 0.0)
    assert haversine_km(*PARIS, *p) * 1000 == pytest.approx(100.0, rel=1e-3)


def test_phi_true_rewards_moving_toward_truth_and_shaping_formula():
    cells = np.array([[0.0, 0.0], [0.0, 20.0]])
    truth = (0.0, 0.0)
    wrong, right = np.array([0.1, 0.9]), np.array([0.9, 0.1])
    assert phi_true(right, cells, truth) > phi_true(wrong, cells, truth)
    assert phi_true(right, cells, truth, mode="decoded") == pytest.approx(MAX_SCORE)
    # Phi(terminal) := 0
    assert shaped_reward(10.0, 3.0, 7.0, gamma=1.0) == pytest.approx(14.0)
    assert shaped_reward(10.0, 3.0, 7.0, terminal=True) == pytest.approx(7.0)
