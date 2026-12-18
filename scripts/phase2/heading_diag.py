"""Post-hoc H0a diagnostic: single-view score by heading relative to the road.

Added after the Phase 2 review (docs/Phase2_critique.md, point 2). For every view of every
evaluation-half location, scores the view's own argmax cell against its node (as if that
node were the truth), and groups views by the angle between the view heading and

- the nearest **road axis**, from the graph's edge bearings (0 = along a road, 90 = facing
  the roadside), and
- the pano's **capture compass** (`compass_deg`), folded to 0..180, for comparison.

    uv run python scripts/phase2/heading_diag.py

Writes experiments/H0a_headroom/results_heading.md. CIs: 95% cluster bootstrap over locations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "phase2"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import split_locations  # noqa: E402

from georl.envs.mapillary_env import MapillaryWorld, road_angle_deg  # noqa: E402
from georl.envs.pano_render import view_id  # noqa: E402
from georl.eval.metrics import cluster_bootstrap_ci  # noqa: E402
from georl.geo import haversine_km  # noqa: E402
from georl.rewards.score import geoguessr_score  # noqa: E402

DEST = ROOT / "experiments" / "H0a_headroom" / "results_heading.md"


def view_table(seeds: list[int], split: str) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        world = MapillaryWorld(head_seed=seed)
        calib, ev = split_locations(world.loc_ids)
        for loc_id in (ev if split == "eval" else calib):
            loc = world.locations[loc_id]
            for nid, node in loc.graph.nodes.items():
                for h in loc.headings:
                    lp = world.view_logp(view_id(nid, h, 1.0))
                    c = world.cells[int(np.argmax(lp))]
                    road = road_angle_deg(loc, nid, h)
                    comp = abs((h - node.compass_deg + 180.0) % 360.0 - 180.0)  # 0..180
                    rows.append({"seed": seed, "loc": loc_id, "junction": loc.has_junction,
                                 "road": np.nan if road is None else 45.0 * round(road / 45.0),
                                 "compass": 45.0 * round(comp / 45.0),
                                 "score": float(geoguessr_score(haversine_km(node.lat, node.lon, c[0], c[1])))})
    return pd.DataFrame(rows)


def _fmt(t) -> str:
    return f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"


def contrast(df: pd.DataFrame, col: str, a: float, b: float) -> tuple[float, float, float]:
    """Location-level paired difference mean(score | col == a) − mean(score | col == b), pooled over seeds."""
    m = df[df[col].isin([a, b])].groupby(["loc", col]).score.mean().unstack()
    m = m.dropna()
    return cluster_bootstrap_ci((m[a] - m[b]).to_numpy(), m.index.to_numpy(), n_boot=4000)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--split", choices=("eval", "calib"), default="eval")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    df = view_table(args.seeds, args.split)
    seeds = sorted(int(s) for s in df.seed.unique())
    L = ["# H0a post-hoc diagnostic: single-view score by heading (written by `scripts/phase2/heading_diag.py`)", "",
         f"{args.split.capitalize()} half: {df['loc'].nunique()} locations, {len(df) // len(seeds)} views per head seed, "
         f"head seeds {seeds}. Each view's argmax cell is scored against its own node. "
         "Differences are location-level means, paired within location and pooled over seeds; "
         "95% cluster-bootstrap CIs over locations.", "",
         "## Relative to the road axis (graph edge bearings)", "",
         "0° = looking along a road at the node (either direction); 90° = perpendicular to every road at the node.", "",
         "| Angle to road | Views per seed | Mean score | " + " | ".join(f"seed {s}" for s in seeds) + " |",
         "|---|---|---|" + "---|" * len(seeds)]
    r = df.dropna(subset=["road"])
    for a, g in r.groupby("road"):
        per = g.groupby("seed").score.mean()
        L.append(f"| {a:.0f}° | {len(g) // len(seeds)} | {g.score.mean():.0f} | " + " | ".join(f"{per[s]:.0f}" for s in seeds) + " |")
    L += ["", "| Contrast | All | Single-road | Junction |", "|---|---|---|---|"]
    for a, b in ((0.0, 90.0), (0.0, 45.0), (45.0, 90.0)):
        cells = [contrast(x, "road", a, b) for x in (r, r[~r.junction], r[r.junction])]
        L.append(f"| {a:.0f}° − {b:.0f}° | " + " | ".join(_fmt(c) for c in cells) + " |")

    L += ["", "## Relative to the pano's capture compass (`compass_deg`), for comparison", "",
          "0° = the direction the pano's centre faces; 180° = behind it.", "",
          "| Angle to compass | Views per seed | Mean score |", "|---|---|---|"]
    for a, g in df.groupby("compass"):
        L.append(f"| {a:.0f}° | {len(g) // len(seeds)} | {g.score.mean():.0f} |")
    c = df.assign(ax=lambda t: np.minimum(t.compass, 180.0 - t.compass))
    L += ["", f"Compass axis (0°/180°) − compass side (90°): {_fmt(contrast(c, 'ax', 0.0, 90.0))}.", "",
          "If the compass contrast is much weaker than the road contrast, the capture compass is often not the "
          "travel direction (e.g. a camera mounted sideways or a non-vehicle capture), so the road axis must come "
          "from the graph."]
    DEST.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("->", DEST)


if __name__ == "__main__":
    main()
