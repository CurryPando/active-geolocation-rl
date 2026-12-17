"""Stage 2: build one pano graph per seed from the Mapillary API.

For each seed:

1. Search --search-radius-m around it for 360 panos and recentre on the densest spot.
   (The first smoke test found no panos within 800 m for 9 of 10 seeds.)
2. Fetch every pano around the new centre. The radius doubles up to --max-radius-m if
   the graph is too small.
3. Thin to one node per --min-spacing-m across all sequences, link sequences and
   intersections, and keep a connected BFS ball of at most --max-nodes nodes.

Locations with fewer than --min-nodes nodes are recorded as failures and skipped on
later runs (unless --retry-failed). Seeds are walked in loc_id order (interleaved by
country). Once a country has --max-ok-per-country ok locations, its remaining seeds are
skipped without any API call and left unrecorded, so raising the cap later picks them up. Every attempt appends a row to manifest.jsonl, so
the run can be stopped and resumed.

Leak guard: recentring can move a graph toward OSV-5M train images, so a graph is
rejected (`train_leak`) if any node is within --min-train-km of a train image. Nodes
that *are* train images are counted too (`n_osv5m_train`).

Usage (PowerShell):
    # token: $env:MAPILLARY_TOKEN = "MLY|..." in this shell, or MAPILLARY_TOKEN=MLY|... in .env
    uv run python scripts/phase2/build_graphs.py --limit 10      # smoke test
    uv run python scripts/phase2/build_graphs.py --target-ok 300  # stop once 300 are ok
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    EMB, EMB_SPLIT, GRAPHS, MANIFEST, OSV, SEEDS, VIEWS, append_jsonl, archive_outputs, graph_path, latest_manifest,
    ok_locations, read_jsonl, views_path,
)

from georl.envs.mapillary_build import BuildConfig, LatSortedIndex, build_location  # noqa: E402
from georl.envs.mapillary_graph import fetch_panos, mapillary_token  # noqa: E402
from georl.geo import haversine_km  # noqa: E402

import numpy as np  # noqa: E402

MAX_CONSECUTIVE_ERRORS = 20


def load_train():
    """(sorted int64 OSV-5M train ids, LatSortedIndex of train locations) for the leak checks."""
    import numpy as np
    import pandas as pd

    meta = pd.read_parquet(OSV / "meta_train.parquet", columns=["id", "latitude", "longitude"])
    ids = pd.to_numeric(meta.id, errors="coerce").dropna()
    return np.sort(ids.astype(np.int64).values), LatSortedIndex(meta.latitude.values, meta.longitude.values)


def min_train_km(index: LatSortedIndex, g, probe_km: float) -> float:
    return min(index.min_dist_km(n.lat, n.lon, probe_km) for n in g.nodes.values())


def start_rebuild(cfg: BuildConfig) -> None:
    """Archive the current run, then start a new manifest that carries over seeds whose
    wide search found nothing (a different graph size cannot change that)."""
    prior = latest_manifest()
    carry = [
        r for r in prior.values()
        if r["status"] == "no_panos" and r.get("n_search") == 0
        and (r.get("build") or {}).get("search_radius_m", 0) >= cfg.search_radius_m
    ]
    archive_outputs((MANIFEST, GRAPHS, VIEWS, EMB), tag="-rebuild")
    for r in carry:
        append_jsonl(MANIFEST, {**r, "carried_over": True})
    print(f"rebuild: carried over {len(carry)} empty seeds, re-attempting the other {len(prior) - len(carry)}")


def clear_outputs(loc_id: str) -> None:
    """Remove a location's earlier graph / views / embeddings, so a rebuild never mixes old and new."""
    from georl.perception.embed import shard_paths

    stale = [graph_path(loc_id), views_path(loc_id), views_path(loc_id).with_name(f"{loc_id}_sheet.jpg"),
             *shard_paths(EMB, EMB_SPLIT, int(loc_id))]
    for path in stale:
        path.unlink(missing_ok=True)


def graph_nodes_latlon(loc_id: str) -> np.ndarray:
    nodes = json.loads(graph_path(loc_id).read_text(encoding="utf-8"))["nodes"]
    return np.array([(n["lat"], n["lon"]) for n in nodes])


def shrink_bbox(bbox, factor=0.5):
    x0, y0, x1, y1 = bbox
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * factor, (y1 - y0) / 2 * factor
    return (cx - hx, cy - hy, cx + hx, cy + hy)


def count_in(sorted_ids, node_ids) -> int:
    import numpy as np

    q = np.array([int(n) for n in node_ids if n.isdigit()], dtype=np.int64)
    if not len(q):
        return 0
    pos = np.clip(np.searchsorted(sorted_ids, q), 0, len(sorted_ids) - 1)
    return int((sorted_ids[pos] == q).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d = BuildConfig()
    ap.add_argument("--search-radius-m", type=float, default=d.search_radius_m, help="0 = build at the seed itself")
    ap.add_argument("--density-radius-m", type=float, default=d.density_radius_m)
    ap.add_argument("--radius-m", type=float, default=d.radius_m)
    ap.add_argument("--max-radius-m", type=float, default=d.max_radius_m)
    ap.add_argument("--min-spacing-m", type=float, default=d.min_spacing_m)
    ap.add_argument("--seq-max-gap-m", type=float, default=d.seq_max_gap_m)
    ap.add_argument("--link-radius-m", type=float, default=d.link_radius_m)
    ap.add_argument("--min-nodes", type=int, default=d.min_nodes)
    ap.add_argument("--max-nodes", type=int, default=d.max_nodes)
    ap.add_argument("--limit", type=int, default=None, help="only attempt this many new seeds")
    ap.add_argument("--target-ok", type=int, default=None, help="stop once this many locations are ok")
    ap.add_argument("--max-ok-per-country", type=int, default=8,
                    help="skip a country's remaining seeds once it has this many ok locations (0 = no cap)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retry-failed", action="store_true", help="re-attempt seeds whose last status was not ok")
    ap.add_argument("--rebuild", action="store_true",
                    help="archive the current manifest/graphs/views/embeddings and rebuild every seed, except seeds "
                         "whose search already found no panos at >= this --search-radius-m (carried over)")
    ap.add_argument("--min-train-km", type=float, default=1.0, help="reject graphs with a node this close to an OSV-5M train image")
    ap.add_argument("--min-loc-sep-km", type=float, default=1.0,
                    help="reject a graph with any node this close to an accepted location's nodes (status overlap)")
    ap.add_argument("--no-leak-check", action="store_true", help="skip loading OSV-5M train metadata")
    args = ap.parse_args()

    cfg = BuildConfig(
        args.search_radius_m, args.density_radius_m, args.radius_m, args.max_radius_m, args.min_spacing_m,
        args.seq_max_gap_m, args.link_radius_m, args.min_nodes, args.max_nodes,
    )
    try:
        mapillary_token()  # fail before recording anything, not once per seed
    except RuntimeError as e:
        sys.exit(str(e))
    seeds = list(read_jsonl(SEEDS))
    if not seeds:
        sys.exit(f"no seeds at {SEEDS}; run sample_seeds.py first")
    if args.rebuild:
        start_rebuild(cfg)
    done = latest_manifest()
    todo = [s for s in seeds if s["loc_id"] not in done or (args.retry_failed and done[s["loc_id"]]["status"] not in ("ok", "render_failed"))]
    todo = todo[: args.limit] if args.limit else todo
    ok_by_country = Counter(r["country"] for r in done.values() if r["status"] == "ok")
    n_ok = sum(ok_by_country.values())
    print(f"{len(seeds)} seeds, {len(done)} attempted ({n_ok} ok), {len(todo)} to do")
    train_ids, train_index = (None, None) if args.no_leak_check else load_train()
    # nodes of every accepted location, so two seeds that recentre onto the same spot
    # don't both become locations (seen once in v2: 0589 / 3576 shared 28 panos)
    taken = [graph_nodes_latlon(l) for l in ok_locations() if graph_path(l).exists()]
    taken = np.concatenate(taken) if taken else np.empty((0, 2))

    import requests

    local = threading.local()

    def fetch(bbox):
        if not hasattr(local, "session"):
            local.session = requests.Session()
        return fetch_panos(bbox, session=local.session)

    def search(bbox):
        """One request, no tiling (a sample is enough to find coverage). If the API rejects
        the box (HTTP 400) or times out on it (5xx, after get_json's retries; seen on 60
        busy European seeds in the first bulk run), shrink it and try again."""
        if not hasattr(local, "session"):
            local.session = requests.Session()
        for _ in range(3):
            try:
                return fetch_panos(bbox, session=local.session, max_depth=0)
            except requests.HTTPError as e:
                code = getattr(e.response, "status_code", None)
                if code is None or not (code == 400 or code >= 500):
                    raise
                bbox = shrink_bbox(bbox)
        return fetch_panos(bbox, session=local.session, max_depth=0)

    def work(seed):
        t0 = time.time()
        try:
            g, stats = build_location(seed["lat"], seed["lon"], fetch, cfg, search=search)
        except Exception as e:  # keep going; the error is recorded in the manifest
            return seed, None, {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]}
        stats["seconds"] = round(time.time() - t0, 1)
        return seed, g, stats

    def capped(country: str) -> bool:
        return bool(args.max_ok_per_country) and ok_by_country[country] >= args.max_ok_per_country

    status = Counter()
    queue = iter(todo)
    k = 0
    streak = 0  # consecutive errors
    with ThreadPoolExecutor(args.workers) as pool:
        running = set()

        def refill():
            while len(running) < args.workers:
                seed = next(queue, None)
                if seed is None:
                    return
                if capped(seed["country"]):
                    status["skipped_country_cap"] += 1
                    continue
                running.add(pool.submit(work, seed))

        refill()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                running.discard(fut)
                seed, g, stats = fut.result()
                k += 1
                if g is not None and train_ids is not None:
                    stats["n_osv5m_train"] = count_in(train_ids, g.nodes)
                    d = min_train_km(train_index, g, max(4 * args.min_train_km, 5.0))
                    stats["min_train_km"] = None if d == float("inf") else round(d, 3)
                    if d < args.min_train_km or stats["n_osv5m_train"]:
                        stats["status"], g = "train_leak", None
                if g is not None and len(taken):
                    pts = np.array([(n.lat, n.lon) for n in g.nodes.values()])
                    d = min(float(haversine_km(a, b, taken[:, 0], taken[:, 1]).min()) for a, b in pts)
                    stats["nearest_loc_km"] = round(d, 3)
                    if d < args.min_loc_sep_km:
                        stats["status"], g = "overlap", None
                if g is not None and capped(seed["country"]):
                    # several workers finished the same country at once; leave it unrecorded
                    status["skipped_country_cap"] += 1
                    continue
                clear_outputs(seed["loc_id"])
                if g is not None:
                    meta = {"seed": seed, "build": cfg.__dict__, "stats": stats}
                    g.to_json(graph_path(seed["loc_id"]), meta=meta)
                    n_ok += 1
                    taken = np.concatenate([taken, np.array([(n.lat, n.lon) for n in g.nodes.values()])])
                    ok_by_country[seed["country"]] += 1
                row = {"loc_id": seed["loc_id"], "country": seed["country"], **stats, "build": cfg.__dict__, "t": int(time.time())}
                row.pop("creators", None)
                append_jsonl(MANIFEST, row)
                status[stats["status"]] += 1
                streak = streak + 1 if stats["status"] == "error" else 0
                if g is not None:
                    extra = (f"{stats['n_nodes']} nodes, {stats['n_junctions']} junctions, extent {stats['extent_m']:.0f} m, "
                             f"recentred {stats.get('recenter_km', 0):.1f} km")
                else:
                    extra = stats.get("error") or f"search found {stats.get('n_search', '?')} panos"
                print(f"[{k}] {seed['loc_id']} {seed['country']}: {stats['status']} {extra} | ok {n_ok}", flush=True)
            reason = None
            if args.target_ok and n_ok >= args.target_ok:
                reason = f"reached --target-ok {args.target_ok}"
            elif streak >= MAX_CONSECUTIVE_ERRORS:
                reason = f"{streak} errors in a row (see the last error above); rerun with --retry-failed once fixed"
            if reason:
                print(f"{reason}; waiting for {len(running)} in-flight seeds to finish (not recorded)")
                for f in running:
                    f.cancel()
                break
            refill()

    print("this run:", dict(status), f"| total ok: {n_ok} in {len(+ok_by_country)} countries")
    if status.get("error"):
        print("errors are retried with --retry-failed (a 401 means the token is missing or wrong)")


if __name__ == "__main__":
    main()
