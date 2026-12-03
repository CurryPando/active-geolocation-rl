import numpy as np
import pytest

from georl.decoders import batch_decode, cell_score_matrix, expected_score_decode
from georl.eval import cluster_bootstrap_ci
from georl.perception import LogPoolBelief
from georl.perception.calibration import ece, fit_log_scale, log_softmax, true_cell_nll
from georl.perception.geocells import GeoCells, build_geocells, latlon_to_xyz, xyz_to_latlon
from georl.perception.multiview import build_episodes, pooled_log_probs
from georl.perception.osv5m import sequence_val_mask


def _toy_points(rng):
    # country A: region R1 with a big sub-region S1 and a tiny S2; country B: tiny, no regions
    lat = np.r_[rng.normal(10, 0.5, 300), rng.normal(12, 0.1, 5), rng.normal(-30, 0.1, 7)]
    lon = np.r_[rng.normal(20, 0.5, 300), rng.normal(22, 0.1, 5), rng.normal(140, 0.1, 7)]
    country = ["A"] * 305 + ["B"] * 7
    region = ["R1"] * 305 + [None] * 7
    sub = ["S1"] * 300 + ["S2"] * 5 + [None] * 7
    return lat, lon, country, region, sub


def test_xyz_roundtrip():
    ll = np.array([[10.0, 20.0], [-45.0, 170.0], [60.0, -120.0]])
    np.testing.assert_allclose(xyz_to_latlon(latlon_to_xyz(ll[:, 0], ll[:, 1])), ll, atol=1e-9)


def test_geocells_merge_split_and_assign(tmp_path):
    lat, lon, country, region, sub = _toy_points(np.random.default_rng(0))
    cells = build_geocells(lat, lon, country, region, sub, min_count=20, max_count=100)
    keys = set(cells.keys)
    assert "A|R1|S1" in keys and "B" in keys
    assert "A|R1|S2" not in keys  # 5 points < min_count: merged up into A|R1 (also too small) -> A
    assert cells.keys.count("A|R1|S1") == 3  # 300 points split into ceil(300/100) pieces
    assert cells.counts.sum() == len(lat)
    lab = cells.assign(lat, lon, country, region, sub)
    assert set(np.array(cells.keys)[lab[305:]]) == {"B"}
    assert set(np.array(cells.keys)[lab[300:305]]) == {"A"}
    # an unseen country falls back to the nearest centre
    far = cells.assign([-30.0], [140.0], ["ZZ"], [None], [None])
    assert cells.keys[far[0]] == "B"
    cells.save(tmp_path / "c.json")
    again = GeoCells.load(tmp_path / "c.json")
    np.testing.assert_array_equal(again.assign(lat, lon, country, region, sub), lab)


def test_sequence_split_is_by_sequence():
    seqs = np.repeat([f"s{i}" for i in range(2000)], 3)
    m = sequence_val_mask(seqs, val_frac=0.1)
    per_seq = m.reshape(-1, 3)
    assert (per_seq.all(1) | ~per_seq.any(1)).all()  # never split within a sequence
    assert 0.06 < m.mean() < 0.14


def test_batch_decode_matches_single_decoder():
    rng = np.random.default_rng(1)
    cells = np.c_[rng.uniform(-50, 60, 40), rng.uniform(-170, 170, 40)]
    S = cell_score_matrix(cells)
    P = rng.dirichlet(np.full(40, 0.3), size=20)
    idx = batch_decode(P, S)
    for p, j in zip(P, idx):
        assert tuple(cells[j]) == pytest.approx(tuple(expected_score_decode(p, cells, top_k=40)), abs=1e-6)
    np.testing.assert_array_equal(batch_decode(P, method="argmax"), P.argmax(1))


def test_pooled_log_probs_matches_logpool_belief():
    rng = np.random.default_rng(2)
    v = log_softmax(rng.normal(size=(3, 4, 6)))
    out = pooled_log_probs(v, alpha=0.8, beta=0.6)
    for e in range(3):
        b = LogPoolBelief(6, alpha=0.8, beta=0.6)
        for t in range(4):
            b.add_view(v[e, t])
            np.testing.assert_allclose(out[e, t], b.log_probs(), atol=1e-10)


def test_fit_log_scale_recovers_temperature():
    rng = np.random.default_rng(3)
    true_logits = rng.normal(size=(4000, 10)) * 2
    labels = np.array([rng.choice(10, p=np.exp(l)) for l in log_softmax(true_logits)])
    w = fit_log_scale(true_logits * 3.0, labels)  # overconfident by 3x
    assert w == pytest.approx(1 / 3, rel=0.15)


def test_calibration_metrics():
    assert ece([0.9, 0.9], [1, 0]) == pytest.approx(0.4)
    lp = np.log([[0.5, 0.5], [0.9, 0.1]])
    np.testing.assert_allclose(true_cell_nll(lp, [0, 1]), [np.log(2), -np.log(0.1)])


def test_build_episodes_modes():
    rng = np.random.default_rng(4)
    n = 400
    lat, lon = rng.normal(0, 0.01, n), rng.normal(0, 0.01, n)  # all within ~3 km
    seq = np.repeat([f"s{i}" for i in range(40)], 10)
    same = build_episodes(lat, lon, seq, n_views=5, radius_km=5, mode="same_sequence")
    assert same.shape == (40, 5)
    assert all(len({seq[i] for i in ep}) == 1 for ep in same)
    cross = build_episodes(lat, lon, seq, n_views=5, radius_km=5, mode="cross_sequence")
    assert len(cross) == 40 and all(len({seq[i] for i in ep}) == 5 for ep in cross)
    assert len(build_episodes(lat, lon, seq, n_views=5, radius_km=0.0001, mode="cross_sequence")) == 0


def test_cluster_bootstrap_wider_than_iid():
    rng = np.random.default_rng(5)
    clusters = np.repeat(np.arange(50), 20)
    x = np.repeat(rng.normal(size=50), 20) + rng.normal(scale=0.1, size=1000)
    m, lo, hi = cluster_bootstrap_ci(x, clusters, n_boot=2000)
    assert lo < m < hi
    assert hi - lo > 0.3  # ~50 effective samples, not 1000


def test_spatial_components_never_share_images():
    from georl.perception.multiview import spatial_components

    rng = np.random.default_rng(6)
    # two far-apart clusters, cross-sequence episodes reuse images within each cluster
    lat = np.r_[rng.normal(0, 0.005, 200), rng.normal(40, 0.005, 200)]
    lon = np.r_[rng.normal(0, 0.005, 200), rng.normal(40, 0.005, 200)]
    seq = np.array([f"s{i}" for i in range(400)])
    eps = build_episodes(lat, lon, seq, n_views=4, radius_km=3, mode="cross_sequence")
    comp = spatial_components(eps, lat, lon, grid_deg=0.1)
    assert len(np.unique(comp)) == 2  # one component per cluster
    for c in np.unique(comp):
        inside, outside = set(eps[comp == c].ravel()), set(eps[comp != c].ravel())
        assert not inside & outside
