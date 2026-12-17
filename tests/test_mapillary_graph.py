import pytest

from georl.envs.mapillary_graph import PanoGraph, bbox_around, build_graph, fetch_panos, parse_image
from georl.geo import offset_m

ORIGIN = (40.0, -105.0)


def _img(i, seq, north_m, east_m, t):
    lat, lon = offset_m(ORIGIN, north_m, east_m)
    return {
        "id": i,
        "computed_geometry": {"type": "Point", "coordinates": [lon, lat]},
        "sequence": seq,
        "captured_at": t,
        "compass_angle": 0.0,
        "creator": {"username": "someone"},
    }


def _graph():
    # sequence A drives north (0, 10, 20, 80 m: the last gap is too large),
    # sequence B crosses A's 10 m node heading east
    raw = [
        _img("a0", "A", 0, 0, 1),
        _img("a1", "A", 10, 0, 2),
        _img("a2", "A", 20, 0, 3),
        _img("a3", "A", 80, 0, 4),
        _img("b0", "B", 10, -15, 1),
        _img("b1", "B", 10, 2, 2),
    ]
    return build_graph([parse_image(d) for d in raw], seq_max_gap_m=30, link_radius_m=12)


def test_parse_image_handles_nested_fields():
    n = parse_image(_img("x", {"id": "S"}, 0, 0, 5))
    assert n.id == "x" and n.sequence == "S" and n.creator == "someone" and n.captured_at == 5
    assert parse_image({"id": "y"}) is None


def test_build_graph_sequence_and_cross_links():
    g = _graph()
    assert "a1" in g.edges["a0"] and "a2" in g.edges["a1"]
    assert "a3" not in g.edges.get("a2", {})  # 60 m gap > seq_max_gap_m
    assert "b1" in g.edges["a1"]  # cross-sequence intersection link (2 m apart)
    assert g.edges["a0"]["a1"] == pytest.approx(0.0, abs=0.01)  # a1 is due north of a0
    assert g.edges["a1"]["a0"] == pytest.approx(180.0, abs=0.01)
    assert g.edges["b0"]["b1"] == pytest.approx(90.0, abs=0.1)


def test_components_largest_and_json_roundtrip(tmp_path):
    g = _graph()
    comps = g.components()
    assert [len(c) for c in comps] == [5, 1]
    big = g.largest_component()
    assert len(big) == 5 and "a3" not in big.nodes
    big.to_json(tmp_path / "g.json")
    back = PanoGraph.from_json(tmp_path / "g.json")
    assert back.nodes == big.nodes and back.edges == big.edges and back.n_edges == big.n_edges


def test_bbox_order_and_size():
    min_lon, min_lat, max_lon, max_lat = bbox_around(*ORIGIN, 100)
    assert min_lon < ORIGIN[1] < max_lon and min_lat < ORIGIN[0] < max_lat
    assert (max_lat - min_lat) == pytest.approx(2 * 100 / 111_195, rel=1e-3)


def test_fetch_requires_token(monkeypatch, tmp_path):
    monkeypatch.delenv("MAPILLARY_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)  # away from any real .env in the repo
    with pytest.raises(RuntimeError, match=".env"):
        fetch_panos(bbox_around(*ORIGIN, 50))


def test_token_from_env_file(monkeypatch, tmp_path):
    from georl.envs.mapillary_graph import mapillary_token, token_from_env_file

    monkeypatch.delenv("MAPILLARY_TOKEN", raising=False)
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    (tmp_path / ".env").write_text('# comment\nOTHER=1\nexport MAPILLARY_TOKEN="MLY|abc"\n', encoding="utf-8")
    assert token_from_env_file(sub) == "MLY|abc"  # found in a parent directory
    monkeypatch.chdir(sub)
    assert mapillary_token() == "MLY|abc"
    monkeypatch.setenv("MAPILLARY_TOKEN", "MLY|env")
    assert mapillary_token() == "MLY|env"  # the environment variable wins
    assert mapillary_token("MLY|explicit") == "MLY|explicit"
    (sub / ".env").write_text("OTHER=1\n", encoding="utf-8")
    assert token_from_env_file(sub) is None  # the nearest .env decides


def test_fetch_sends_token_in_header_not_url():
    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [_img("z", "S", 0, 0, 1)]}

    class FakeSession:
        def get(self, url, params, headers, timeout):
            self.params, self.headers = params, headers
            return FakeResp()

    s = FakeSession()
    nodes = fetch_panos(bbox_around(*ORIGIN, 50), token="MLY|secret", session=s)
    assert [n.id for n in nodes] == ["z"]
    assert s.headers["Authorization"] == "OAuth MLY|secret"
    assert "access_token" not in s.params and s.params["is_pano"] == "true"
