import ast
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("build_kaggle_notebook", ROOT / "scripts" / "build_kaggle_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name, build", [("embed_osv5m", "build_notebook"), ("vlm_probe", "build_vlm_notebook")])
def test_committed_notebook_is_up_to_date(name, build):
    """Fails if an inlined module or the builder changed without re-running scripts/build_kaggle_notebook.py."""
    committed = json.loads((ROOT / "notebooks" / "kaggle" / f"{name}.ipynb").read_text(encoding="utf-8"))
    assert committed == getattr(_builder(), build)()


@pytest.mark.parametrize("smoke", [True, False])
def test_sanity_cell_runs_in_smoke_and_full_mode(tmp_path, smoke):
    """Execute the notebook's sanity cell on fake embeddings. It must produce a report in both modes."""
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    torch = pytest.importorskip("torch")
    from georl.perception import embed as ge

    rng = np.random.default_rng(0)
    out = tmp_path / "osv5m_streetclip"
    centre = {"FR": (46.0, 2.0), "DE": (51.0, 10.0), "US": (39.0, -98.0)}
    protos = {c: rng.standard_normal(8) for c in centre}  # shared "country look" across splits

    def fake_split(split, n, shard_dir):
        countries = rng.choice(list(centre), n)
        emb = np.stack([protos[c] + 0.3 * rng.standard_normal(8) for c in countries]).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        ids = np.array([f"{split}{i}" for i in range(n)])
        ge.save_shard(shard_dir, split, 0, emb.astype(np.float16), ids)
        pd.DataFrame({
            "id": ids,
            "latitude": [centre[c][0] for c in countries],
            "longitude": [centre[c][1] for c in countries],
            "country": countries,
            "sequence": [f"{split}-seq{i // 5}" for i in range(n)],
        }).to_parquet(out / f"meta_{split}.parquet", index=False)

    out.mkdir()
    fake_split("test", 60, out / "smoke" if smoke else out)
    fake_split("train", 90, out)
    ns = {
        "ge": ge, "np": np, "pd": pd, "torch": torch, "json": json, "encoder": None, "clip": None,
        "OUT_DIR": out, "SHARDS": {"test": [0], "train": [0]}, "SMOKE_TEST": smoke,
        "SANITY_QUERIES": 50, "device": "cpu",
    }
    exec(_builder().SANITY, ns)
    report = json.loads(((out / "smoke") if smoke else out).joinpath("sanity_knn.json").read_text())
    assert report["mode"] == ("leave-one-sequence-out within test" if smoke else "test vs train")
    assert report["n"] > 0 and report["country_acc"] > report["majority_country_acc"]


@pytest.mark.parametrize("build", ["build_notebook", "build_vlm_notebook"])
def test_notebook_code_cells_parse(build):
    nb = getattr(_builder(), build)()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = [ln for ln in "".join(cell["source"]).splitlines() if not ln.startswith(("!", "%%"))]
        ast.parse("\n".join(lines))
