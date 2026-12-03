import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("build_kaggle_notebook", ROOT / "scripts" / "build_kaggle_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_notebook_is_up_to_date():
    """Fails if embed.py or the builder changed without re-running scripts/build_kaggle_notebook.py."""
    committed = json.loads((ROOT / "notebooks" / "kaggle" / "embed_osv5m.ipynb").read_text(encoding="utf-8"))
    assert committed == _builder().build_notebook()


def test_notebook_code_cells_parse():
    nb = _builder().build_notebook()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = [ln for ln in "".join(cell["source"]).splitlines() if not ln.startswith(("!", "%%"))]
        ast.parse("\n".join(lines))
