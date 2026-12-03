import io
import zipfile

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from georl.perception import embed  # noqa: E402


def _jpeg(color=(200, 30, 30), size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def shard_zip(tmp_path):
    path = tmp_path / "00.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("00/111.jpg", _jpeg((255, 0, 0)))
        zf.writestr("00/222.jpg", _jpeg((0, 255, 0), (40, 80)))
        zf.writestr("00/333.jpg", b"not really a jpeg")  # corrupt
        zf.writestr("00/notes.txt", b"ignore me")
        zf.writestr("__MACOSX/00/._111.jpg", b"resource fork")
        zf.writestr("00/444.PNG", _png())
    return path


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (30, 30), (0, 0, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_list_zip_images_filters_and_sorts(shard_zip):
    pairs = embed.list_zip_images(shard_zip)
    assert [i for _, i in pairs] == ["111", "222", "333", "444"]
    assert pairs[0][0] == "00/111.jpg"


def test_clip_preprocess_shape_and_normalisation():
    gray = tuple(int(round(m * 255)) for m in embed.CLIP_MEAN)
    out = embed.clip_preprocess(Image.new("RGB", (100, 50), gray), 32)
    assert out.shape == (3, 32, 32) and out.dtype == np.float32
    assert np.abs(out).max() < 0.05  # the CLIP-mean colour maps to ~0
    tall = embed.clip_preprocess(Image.new("L", (20, 90), 255), 16)  # grayscale + upscaling
    assert tall.shape == (3, 16, 16)


def test_dataset_flags_corrupt_images_and_pickles(shard_zip):
    import pickle

    members = [m for m, _ in embed.list_zip_images(shard_zip)]
    ds = embed.ZipImageDataset(shard_zip, members, 24)
    x, i, ok = ds[0]
    assert x.shape == (3, 24, 24) and i == 0 and ok
    x, i, ok = ds[2]
    assert not ok and np.all(x == 0)
    clone = pickle.loads(pickle.dumps(ds))  # open handle must not be pickled (DataLoader workers on Windows)
    assert clone._zf is None and len(clone) == 4


def test_save_is_done_and_load(tmp_path):
    out = tmp_path / "out"
    assert not embed.is_done(out, "test", 0)
    embed.save_shard(out, "test", 0, np.ones((3, 4), np.float16), np.array(["a", "b", "c"]))
    embed.save_shard(out, "test", 2, np.zeros((1, 4), np.float16), np.array(["d"]))
    assert embed.is_done(out, "test", 0) and embed.is_done(out, "test", 2)
    # a half-written shard (ids only) does not count and is not loaded
    np.save(out / "ids_test_05.npy", np.array(["x"]))
    (out / "emb_test_07.tmp.npy").write_bytes(b"junk")
    assert not embed.is_done(out, "test", 5)
    emb, ids, shards = embed.load_embeddings(out, "test")
    assert shards == [0, 2] and emb.shape == (4, 4) and list(ids) == ["a", "b", "c", "d"]
    with pytest.raises(ValueError):
        embed.save_shard(out, "test", 9, np.ones((2, 4)), np.array(["a"]))


def test_geolocation_report_and_haversine():
    true = np.array([[0.0, 0.0], [10.0, 10.0]])
    pred = np.array([[0.0, 0.0], [10.0, 12.0]])
    r = embed.geolocation_report(pred, true, ["FR", "DE"], ["FR", "AT"])
    assert r["n"] == 2 and r["acc@1km"] == 0.5 and r["acc@750km"] == 1.0 and r["country_acc"] == 0.5
    assert embed.haversine_km(0, 0, 0, 1) == pytest.approx(111.19, rel=1e-3)


# ---------------------------------------------------------- torch-dependent parts
# (skipped per test, so the tests above still run without the `embed` extra)


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


@pytest.fixture
def tiny_clip(torch):
    transformers = pytest.importorskip("transformers")
    cfg = transformers.CLIPConfig(
        text_config=dict(vocab_size=99, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, max_position_embeddings=16),
        vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                           image_size=24, patch_size=8),
        projection_dim=8,
    )
    torch.manual_seed(0)
    return transformers.CLIPModel(cfg).eval()


def test_encoder_matches_clip_forward(torch, tiny_clip):
    # Reference: CLIPModel.forward's image_embeds (normalised), stable across transformers versions.
    # get_image_features changed return type in transformers 5, which is why embed.py avoids it.
    enc = embed.build_image_encoder(tiny_clip)
    x = torch.randn(2, 3, 24, 24)
    with torch.inference_mode():
        ours = torch.nn.functional.normalize(enc(x), dim=-1)
        ref = tiny_clip(pixel_values=x, input_ids=torch.tensor([[1, 2, 3]])).image_embeds
    torch.testing.assert_close(ours, ref)


def test_embed_zip_shard_end_to_end(torch, tiny_clip, shard_zip, tmp_path):
    enc = embed.build_image_encoder(tiny_clip)
    out = tmp_path / "emb"
    stats = embed.embed_zip_shard(shard_zip, out, "test", 0, enc, 24, "cpu", torch.float32, batch_size=3, num_workers=0)
    assert stats["n"] == 3 and stats["failed"] == ["333"]
    assert embed.is_done(out, "test", 0)
    emb, ids, _ = embed.load_embeddings(out, "test")
    assert list(ids) == ["111", "222", "444"] and emb.shape == (3, 8) and emb.dtype == np.float16
    np.testing.assert_allclose(np.linalg.norm(emb.astype(np.float32), axis=1), 1.0, atol=2e-3)
    # same image -> same embedding regardless of batch composition
    stats2 = embed.embed_zip_shard(shard_zip, tmp_path / "e2", "test", 0, enc, 24, "cpu", torch.float32,
                                   batch_size=1, num_workers=0, limit=1)
    emb2, ids2, _ = embed.load_embeddings(tmp_path / "e2", "test")
    assert stats2["n"] == 1 and list(ids2) == ["111"]
    np.testing.assert_allclose(emb2[0].astype(np.float32), emb[0].astype(np.float32), atol=2e-3)


def test_knn_indices_finds_self(torch):
    rng = np.random.default_rng(0)
    ref = rng.standard_normal((50, 8)).astype(np.float32)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    q = ref[[3, 17, 42]]
    nn = embed.knn_indices(q, ref, k=2, chunk=2)
    assert nn.shape == (3, 2) and list(nn[:, 0]) == [3, 17, 42]


def test_nearest_other_group_skips_own_sequence(torch):
    ref = np.array([[1, 0], [0.99, 0.14], [0, 1], [0.1, 0.99]], dtype=np.float32)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    groups = np.array(["s1", "s1", "s2", "s3"])
    nn = embed.nearest_other_group(ref, ref, groups, groups, k=4)
    # 0 and 1 share s1, so each must skip the other and itself
    assert nn[0] not in (0, 1) and nn[1] not in (0, 1)
    assert nn[2] == 3 and nn[3] == 2
    # every reference in the same group -> -1
    assert list(embed.nearest_other_group(ref[:2], ref[:2], groups[:2], groups[:2], k=2)) == [-1, -1]


def test_slim_metadata_mixed_types_read_as_text(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import warnings

    import pandas as pd

    rows = ["id,latitude,longitude,country,city"]
    rows += [f"{i},1.0,2.0,FR,Paris" for i in range(150_000)]
    rows += [f"{i},1.0,2.0,US,1600" for i in range(150_000, 300_000)]  # numeric-looking city names
    csv = tmp_path / "mixed.csv"
    csv.write_text("\n".join(rows) + "\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a DtypeWarning would fail the test
        embed.slim_metadata(csv, tmp_path / "m.parquet")
    df = pd.read_parquet(tmp_path / "m.parquet")
    assert df["city"].map(type).eq(str).all() and df["latitude"].dtype == float


def test_slim_metadata(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import pandas as pd

    csv = tmp_path / "test.csv"
    csv.write_text("id,latitude,longitude,country,thumb_original_url,sequence\n"
                   "00123,1.5,2.5,FR,http://x,0042\n9,3.0,4.0,DE,http://y,7\n")
    missing = embed.slim_metadata(csv, tmp_path / "m.parquet")
    df = pd.read_parquet(tmp_path / "m.parquet")
    assert list(df.columns) == ["id", "latitude", "longitude", "country", "sequence"]
    assert list(df["id"]) == ["00123", "9"] and list(df["sequence"]) == ["0042", "7"]  # leading zeros kept
    assert "city" in missing and "thumb_original_url" not in df
