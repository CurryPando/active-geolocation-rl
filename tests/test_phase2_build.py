import numpy as np
import pytest

from georl.envs.mapillary_build import BuildConfig, LatSortedIndex, build_location, densest_point, interleave_by_country, sample_seeds
from georl.envs.mapillary_graph import PanoNode, build_graph, get_json, thin_by_spacing
from georl.envs.pano_render import equirect_to_perspective, headings, parse_view_id, view_id
from georl.geo import haversine_km, offset_m

ORIGIN = (40.0, -105.0)


def _node(i, seq, north_m, east_m, t):
    lat, lon = offset_m(ORIGIN, north_m, east_m)
    return PanoNode(str(i), lat, lon, 0.0, seq, t, "someone")


def _grid(n_rows=6, n_cols=6, step=10.0, frames_per_step=4):
    """Streets every `step` m both ways. Each street is its own sequence, captured every step/frames_per_step m."""
    nodes, k = [], 0
    length = (max(n_rows, n_cols) - 1) * step
    for r in range(n_rows):  # east-west streets
        for j in range(int(length / step * frames_per_step) + 1):
            nodes.append(_node(f"ew{r}_{j}", f"EW{r}", r * step, j * step / frames_per_step, j))
    for c in range(n_cols):  # north-south streets
        for j in range(int(length / step * frames_per_step) + 1):
            nodes.append(_node(f"ns{c}_{j}", f"NS{c}", j * step / frames_per_step, c * step + 0.5, j))
    return nodes


# ------------------------------------------------------------------ render ---
def _lon_pano(w=720, h=360):
    """Equirect test pattern: red = column (yaw), green = row (elevation)."""
    cols = np.tile(np.arange(w) * 255 // (w - 1), (h, 1))
    rows = np.tile((np.arange(h) * 255 // (h - 1))[:, None], (1, w))
    return np.stack([cols, rows, np.zeros_like(cols)], -1).astype(np.uint8)


@pytest.mark.parametrize("heading,pano_heading", [(0, 0), (90, 0), (90, 90), (200, 30), (350, 10)])
def test_render_centre_pixel_faces_heading(heading, pano_heading):
    pano = _lon_pano()
    view = equirect_to_perspective(pano, heading, pano_heading, fov_deg=60, size=65)
    # column facing `heading` in this pano: u/W = (heading - pano_heading)/360 + 0.5
    expected_u = (((heading - pano_heading) / 360 + 0.5) % 1.0) * pano.shape[1]
    got_u = view[32, 32, 0] / 255 * (pano.shape[1] - 1)
    assert abs(got_u - expected_u) <= 3 or abs(abs(got_u - expected_u) - pano.shape[1]) <= 3
    assert abs(int(view[32, 32, 1]) - 127) <= 2  # horizon row


def test_render_orientation_and_fov():
    pano = _lon_pano()
    view = equirect_to_perspective(pano, 0, 0, fov_deg=90, size=101)
    assert view[50, 0, 0] < view[50, 50, 0] < view[50, 100, 0]  # right = clockwise = increasing yaw
    assert view[0, 50, 1] < view[50, 50, 1] < view[100, 50, 1]  # image top = sky = top rows of the pano
    # left edge of a 90 degree view faces heading - 45 degrees
    left_u = view[50, 0, 0] / 255 * 719
    assert left_u == pytest.approx((-45 / 360 + 0.5) * 720, abs=4)
    zoomed = equirect_to_perspective(pano, 0, 0, fov_deg=45, size=101)
    assert (zoomed[50, 100, 0] - zoomed[50, 0, 0]) < (view[50, 100, 0] - view[50, 0, 0])


def test_render_wraps_seam_and_keeps_dtype():
    pano = _lon_pano()
    view = equirect_to_perspective(pano, 180, 0, fov_deg=90, size=33)  # straddles the u = 0 / W seam
    assert view.dtype == np.uint8 and view.shape == (33, 33, 3)
    assert view[16, 0, 0] > 200 and view[16, -1, 0] < 50
    assert equirect_to_perspective(pano[..., 0], 0, size=9).shape == (9, 9)


def test_view_ids_roundtrip():
    assert headings(4) == [0.0, 90.0, 180.0, 270.0]
    assert headings(3, 10) == [10.0, 130.0, 250.0]
    vid = view_id("12345", 45.0, 1.0)
    assert vid == "12345_h045_z1" and parse_view_id(vid) == ("12345", 45, 1.0)
    assert parse_view_id(view_id("9", 359.6, 2.5)) == ("9", 0, 2.5)


# ------------------------------------------------------------------- graph ---
def test_thin_by_spacing_per_sequence():
    nodes = [_node(f"a{i}", "A", i * 2.5, 0, i) for i in range(21)]  # 50 m at 2.5 m spacing
    nodes += [_node("solo", None, 0, 50, None)]
    kept = thin_by_spacing(nodes, 9.0)  # 4 frames = 10 m clears it; 3 frames = 7.5 m does not
    a = sorted((n for n in kept if n.sequence == "A"), key=lambda n: n.captured_at)
    assert [n.id for n in a] == ["a0", "a4", "a8", "a12", "a16", "a20"]
    assert any(n.id == "solo" for n in kept)
    assert len(thin_by_spacing(nodes, 0)) == len(nodes)


def test_bfs_ball_is_connected_compact_and_capped():
    g = build_graph(thin_by_spacing(_grid(), 9.0), seq_max_gap_m=25, link_radius_m=12)
    big = g.largest_component()
    start = big.nearest_node(*offset_m(ORIGIN, 25, 25))
    ball = big.bfs_ball(start, 20)
    assert len(ball) == 20 and len(ball.components()) == 1
    # compact: nothing in the ball is further from the start than the farthest-out 20 nodes would be
    s = big.nodes[start]
    d_ball = max(haversine_km(s.lat, s.lon, n.lat, n.lon) for n in ball.nodes.values())
    assert d_ball * 1000 < 40
    assert len(big.bfs_ball(start, 10_000)) == len(big)


def test_build_location_expands_radius_then_trims():
    nodes = _grid()
    calls = []

    def fetch(bbox):
        calls.append(bbox)
        width_m = (bbox[3] - bbox[1]) * 111_195 / 2
        # pretend the API only covers what is inside the bbox; a tiny first radius sees too little
        return [n for n in nodes if abs(n.lat - ORIGIN[0]) * 111_195 <= width_m and width_m > 15]

    # global thinning leaves about one node per grid intersection, so it takes radius 40 m to reach min_nodes
    cfg = BuildConfig(search_radius_m=0, radius_m=10, max_radius_m=160, min_spacing_m=9, seq_max_gap_m=25, link_radius_m=12, min_nodes=20, max_nodes=25)
    g, stats = build_location(*offset_m(ORIGIN, 20, 20), fetch, cfg)
    assert stats["status"] == "ok" and len(calls) >= 3 and stats["radius_m"] == 40
    assert 20 <= len(g) == stats["n_nodes"] <= 25 and len(g.components()) == 1
    assert stats["n_junctions"] > 0 and stats["edge_m_median"] == pytest.approx(10, abs=1.5)


def test_build_location_reports_failure():
    g, stats = build_location(*ORIGIN, lambda bbox: [], BuildConfig(search_radius_m=0, radius_m=100, max_radius_m=400))
    assert g is None and stats["status"] == "no_panos" and stats["n_panos"] == 0 and stats["radius_m"] == 400
    calls = []
    g, stats = build_location(*ORIGIN, lambda bbox: calls.append(bbox) or [], BuildConfig())
    assert g is None and stats["status"] == "no_panos" and stats["n_search"] == 0 and len(calls) == 1


def test_thinning_dedupes_repeat_drives_of_one_road():
    # the smoke-test failure: 4 drives of one road became a 30-node clump with degree up to 10
    drives = [_node(f"d{k}_{i}", f"D{k}", i * 3.0, k * 1.5, i) for k in range(4) for i in range(40)]  # 120 m, 3 m apart
    kept = thin_by_spacing(drives, 10.0)
    assert 11 <= len(kept) <= 14  # ~ one node per 10 m of road, not four
    g = build_graph(kept, seq_max_gap_m=30, link_radius_m=12)
    assert max(len(v) for v in g.edges.values()) <= 4 and len(g.components()) == 1


def test_densest_point_prefers_coverage_then_proximity():
    sparse = [_node("near", "S", 50, 0, 0)]
    dense = [_node(f"c{i}", "C", 2000 + i * 10, 0, i) for i in range(20)]
    lat, lon = densest_point(sparse + dense, 150, *ORIGIN)
    assert 2050 <= haversine_km(ORIGIN[0], ORIGIN[1], lat, lon) * 1000 <= 2150  # middle of the dense cluster
    twins = [_node("a", "A", 100, 0, 0), _node("b", "B", -500, 0, 0)]
    assert densest_point(twins, 150, *ORIGIN) == (twins[0].lat, twins[0].lon)


def test_densest_point_prefers_junctions_over_a_longer_straight_road():
    straight = [_node(f"s{i}", "S", 1000 + i * 10, 0, i) for i in range(30)]  # one road, many nodes
    cross = [_node(f"x{i}", "X", -1000, (i - 5) * 10, i) for i in range(11)]
    cross += [_node(f"y{i}", "Y", -1000 + (i - 5) * 10, 0.5, i) for i in range(11) if i != 5]
    lat, lon = densest_point(straight + cross, 150, *ORIGIN)
    assert haversine_km(lat, lon, *offset_m(ORIGIN, -1000, 0)) * 1000 < 60


def test_build_location_recentres_on_coverage():
    nodes = [_node(n.id, n.sequence, (n.lat - ORIGIN[0]) * 111_195 + 2000, 0, n.captured_at) for n in _grid()]
    nodes = [PanoNode(n.id, n.lat, *offset_m(ORIGIN, 0, 0)[1:], n.compass_deg, n.sequence, n.captured_at, n.creator) for n in nodes]
    grid = [PanoNode(a.id, a.lat, b.lon, 0.0, a.sequence, a.captured_at, "x") for a, b in zip(nodes, _grid())]

    def fetch(bbox):
        x0, y0, x1, y1 = bbox
        return [n for n in grid if x0 <= n.lon <= x1 and y0 <= n.lat <= y1]

    cfg = BuildConfig(search_radius_m=3000, radius_m=100, max_radius_m=200, min_spacing_m=9, seq_max_gap_m=25, link_radius_m=12, min_nodes=15, max_nodes=25)
    g, stats = build_location(*ORIGIN, fetch, cfg)
    assert stats["status"] == "ok" and len(g) == 25
    assert 1.9 <= stats["recenter_km"] <= 2.1 and stats["seed_offset_m"] > 1900


# ------------------------------------------------------------------- seeds ---
def test_lat_sorted_index_matches_brute_force():
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(39, 41, 5000), rng.uniform(-106, -104, 5000)
    idx = LatSortedIndex(np.append(lat, np.nan), np.append(lon, 0.0))
    assert len(idx) == 5000
    for qlat, qlon in rng.uniform([39.2, -105.8], [40.8, -104.2], (20, 2)):
        brute = haversine_km(qlat, qlon, lat, lon).min()
        assert idx.min_dist_km(qlat, qlon, 50) == pytest.approx(brute)
    assert idx.min_dist_km(0.0, 0.0, 10) == float("inf")


def test_sample_seeds_caps_separation_and_train_distance():
    rng = np.random.default_rng(1)
    n = 3000
    lat, lon = rng.uniform(-60, 60, n), rng.uniform(-180, 180, n)
    country = np.where(lon < 0, "AA", np.where(lat < 0, "BB", "CC"))
    # a training image sits right next to every 3rd candidate
    train = LatSortedIndex(lat[::3] + 0.001, lon[::3])
    seeds = sample_seeds(lat, lon, country, np.arange(n).astype(str), n=50, per_country=10, min_sep_km=500,
                         train_index=train, min_train_km=1.0, rng_seed=0)
    assert len(seeds) == 30  # 3 countries x cap 10
    assert {s.country for s in seeds} == {"AA", "BB", "CC"}
    pts = np.array([(s.lat, s.lon) for s in seeds])
    d = haversine_km(pts[:, None, 0], pts[:, None, 1], pts[None, :, 0], pts[None, :, 1]) + np.eye(len(pts)) * 1e9
    assert d.min() >= 500
    assert all(s.min_train_km >= 1.0 for s in seeds)
    assert all(int(s.source_id) % 3 != 0 for s in seeds)
    assert [s.loc_id for s in seeds[:3]] == ["0000", "0001", "0002"]
    assert len({s.country for s in seeds[:3]}) == 3  # interleaved: every country appears early
    again = sample_seeds(lat, lon, country, np.arange(n).astype(str), 50, 10, 500, train, 1.0, rng_seed=0)
    assert again == seeds


# -------------------------------------------------------------------- http ---
class _Resp:
    def __init__(self, status, payload=None):
        self.status_code, self.payload = status, payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


class _Session:
    def __init__(self, statuses):
        self.statuses, self.calls = list(statuses), 0

    def get(self, url, params, headers, timeout):
        self.calls += 1
        s = self.statuses.pop(0)
        return _Resp(s, {"ok": True})


def test_get_json_retries_transient_errors_only():
    import requests

    s = _Session([429, 503, 200])
    assert get_json(s, "u", {}, "tok", retries=3, backoff_s=0) == {"ok": True} and s.calls == 3
    s = _Session([401, 200])
    with pytest.raises(requests.HTTPError):
        get_json(s, "u", {}, "tok", retries=3, backoff_s=0)
    assert s.calls == 1
    s = _Session([500, 500, 500])
    with pytest.raises(requests.HTTPError):
        get_json(s, "u", {}, "tok", retries=2, backoff_s=0)
    assert s.calls == 3


def test_interleave_by_country_round_robins_and_renumbers():
    from georl.envs.mapillary_build import Seed

    raw = [Seed(str(i), 0.0, float(i), c, str(i), 9.0) for i, c in enumerate("UUUUAUB")]
    out = interleave_by_country(raw)
    assert [s.country for s in out] == list("UABUUUU")
    assert [s.source_id for s in out[:3]] == ["0", "4", "6"]
    assert [s.loc_id for s in out] == [f"{k:04d}" for k in range(7)]


def test_default_config_keeps_junctions_connected_and_reaches_far():
    """v2 defaults (20 m spacing, 30 m links, 60 nodes) on a city grid: 100 m blocks,
    each street its own drive captured every 3 m."""
    from dataclasses import replace as dc_replace

    nodes = []
    for r in range(6):
        nodes += [_node(f"ew{r}_{j}", f"EW{r}", r * 100.0, j * 3.0, j) for j in range(168)]  # 500 m
    for c in range(6):
        nodes += [_node(f"ns{c}_{j}", f"NS{c}", j * 3.0, c * 100.0 + 0.7, j) for j in range(168)]

    def fetch(bbox):
        x0, y0, x1, y1 = bbox
        return [n for n in nodes if x0 <= n.lon <= x1 and y0 <= n.lat <= y1]

    cfg = dc_replace(BuildConfig(), search_radius_m=0)
    g, stats = build_location(*offset_m(ORIGIN, 250, 250), fetch, cfg)
    assert stats["status"] == "ok" and len(g) == cfg.max_nodes and len(g.components()) == 1
    assert stats["n_junctions"] >= 4  # crossing streets stay linked despite 20 m thinning
    assert 15 <= stats["edge_m_median"] <= 25
    assert stats["extent_m"] > 150


def test_build_config_rejects_links_shorter_than_spacing():
    with pytest.raises(ValueError, match="link_radius_m"):
        BuildConfig(min_spacing_m=20, link_radius_m=15)
    with pytest.raises(ValueError, match="seq_max_gap_m"):
        BuildConfig(min_spacing_m=20, link_radius_m=30, seq_max_gap_m=20)


def test_prune_to_rendered_keeps_largest_connected_rest():
    from georl.envs.mapillary_build import prune_to_rendered
    from georl.envs.mapillary_graph import PanoGraph, PanoNode

    # a path a-b-c-d-e-f; losing c splits it into {a,b} and {d,e,f}
    ids = list("abcdef")
    nodes = {k: PanoNode(k, 0.0, i * 1e-4, None, "s", None, None) for i, k in enumerate(ids)}
    edges = {k: {} for k in ids}
    for a, b in zip(ids, ids[1:]):
        edges[a][b] = 90.0
        edges[b][a] = 270.0
    g = PanoGraph(nodes, edges)
    assert prune_to_rendered(g, [], 3) is g
    kept = prune_to_rendered(g, ["c"], 3)
    assert set(kept.nodes) == {"d", "e", "f"}
    assert "c" not in kept.edges.get("d", {})
    assert prune_to_rendered(g, ["c"], 4) is None
    assert prune_to_rendered(g, ids, 1) is None


def test_sample_seeds_append_continues_ids_and_keeps_its_distance():
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(0, 1, 300), rng.uniform(0, 1, 300)
    cc, ids = ["A", "B"] * 150, [str(i) for i in range(300)]
    kw = dict(n=20, per_country=15, min_sep_km=5.0)
    old = sample_seeds(lat, lon, cc, ids, **kw)
    new = sample_seeds(lat, lon, cc, ids, **kw, rng_seed=1, existing=np.array([(s.lat, s.lon) for s in old]), first_id=4000)
    assert [s.loc_id for s in new] == [f"{4000 + i}" for i in range(len(new))] and new
    for s in new:
        assert min(haversine_km(s.lat, s.lon, o.lat, o.lon) for o in old) >= 5.0


def test_splits_are_frozen_disjoint_and_match_the_original_rule():
    from georl.splits import calib_eval, load_splits, original_locations

    sp = load_splits()
    assert [len(sp[k]) for k in ("train", "val", "eval")] == [108, 40, 148]
    ids = original_locations()
    perm = np.random.default_rng(0).permutation(len(ids))
    calib, ev = calib_eval()
    assert calib + ev == [ids[i] for i in perm]
    assert not set(sp.get("test", [])) & set(ids)
