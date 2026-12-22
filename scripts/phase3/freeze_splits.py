"""Write the location splits to experiments/splits.json, so new locations cannot reshuffle them.

    uv run python scripts/phase3/freeze_splits.py              # once: freeze the original 296 locations
    uv run python scripts/phase3/freeze_splits.py --add-test   # once: freeze the newly built ones as `test`

Neither form ever changes a split that is already in the file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

from common import ok_locations  # noqa: E402

from georl.splits import SPLITS_FILE  # noqa: E402

N_VAL, SPLIT_SEED = 40, 0


def original_splits(loc_ids: list[str]) -> dict[str, list[str]]:
    """The rule every script used before the freeze: permute the sorted ids, first half = calibration."""
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(loc_ids))
    order, half = [loc_ids[i] for i in perm], len(loc_ids) // 2
    return {"train": order[:half - N_VAL], "val": order[half - N_VAL:half], "eval": order[half:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add-test", action="store_true")
    args = ap.parse_args()
    day = time.strftime("%Y-%m-%d")
    if args.add_test:
        doc = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
        if "test" in doc["splits"]:
            sys.exit("the test split is already frozen")
        used = {l for v in doc["splits"].values() for l in v}
        doc["splits"]["test"] = [l for l in ok_locations() if l not in used]
        doc["frozen"]["test"] = day
    else:
        if SPLITS_FILE.exists():
            sys.exit(f"{SPLITS_FILE} exists; frozen splits are never recomputed")
        doc = {"frozen": {"train / val / eval": day}, "splits": original_splits(ok_locations())}
    SPLITS_FILE.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print({k: len(v) for k, v in doc["splits"].items()}, "->", SPLITS_FILE)


if __name__ == "__main__":
    main()
