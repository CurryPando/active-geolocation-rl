"""Build one navigable pano graph around a location from Mapillary.

Usage (PowerShell):
    $env:MAPILLARY_TOKEN = "MLY|..."
    uv run python scripts/build_mapillary_graph.py --lat 48.8584 --lon 2.2945 --radius-m 150 --out data/graphs/paris.json
"""

from __future__ import annotations

import argparse

from georl.envs.mapillary_graph import bbox_around, build_graph, fetch_panos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--radius-m", type=float, default=150.0)
    ap.add_argument("--seq-max-gap-m", type=float, default=30.0)
    ap.add_argument("--link-radius-m", type=float, default=12.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    panos = fetch_panos(bbox_around(args.lat, args.lon, args.radius_m))
    graph = build_graph(panos, args.seq_max_gap_m, args.link_radius_m)
    main_comp = graph.largest_component()
    print(f"panos: {len(panos)}  nodes: {len(graph)}  edges: {graph.n_edges}  components: {len(graph.components())}")
    print(f"largest component: {len(main_comp)} nodes, {main_comp.n_edges} edges -> {args.out}")
    main_comp.to_json(args.out)


if __name__ == "__main__":
    main()
