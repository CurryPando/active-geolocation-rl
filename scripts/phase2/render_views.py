"""Stage 3: render full-FOV views for every node of every built graph.

For each node: fetch a fresh signed thumbnail URL of the equirectangular pano, download
it, and render --headings evenly spaced pinhole views at each --zooms level
(FOV = --fov / zoom). Views go into views/<loc_id>.zip as JPEGs named by
georl.envs.pano_render.view_id, plus a views.json index. The zip is written to a
temp file and renamed, so a finished zip is always complete.

Only zoom 1 views feed the belief (full-FOV gating, PLAN.md §4). Zoomed views are
for the A2 text channel; add them with e.g. --zooms 1,2,4 (they are cheap to render,
the pano download dominates). --keep-pano stores the equirect pano in the zip too
(~0.5 MB per node at 2048 px), so A2 can crop at any zoom later without re-downloading.

Usage (PowerShell):
    # token: $env:MAPILLARY_TOKEN = "MLY|..." in this shell, or MAPILLARY_TOKEN=MLY|... in .env
    uv run --extra embed python scripts/phase2/render_views.py --limit 3 --contact-sheet
    uv run --extra embed python scripts/phase2/render_views.py
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import MANIFEST, VIEWS, append_jsonl, graph_path, latest_manifest, ok_locations, views_path  # noqa: E402

import numpy as np  # noqa: E402

from georl.envs.mapillary_build import graph_stats, prune_to_rendered  # noqa: E402
from georl.envs.mapillary_graph import PanoGraph, fetch_image_fields, mapillary_token, read_graph_meta  # noqa: E402
from georl.envs.pano_render import equirect_to_perspective, headings, view_id  # noqa: E402

THUMB_FIELDS = {"1024": "thumb_1024_url", "2048": "thumb_2048_url", "original": "thumb_original_url"}


def download_pano(node_id: str, thumb: str, session) -> tuple[np.ndarray, bytes, float | None]:
    """(H x W x 3 uint8 pano, original JPEG bytes, compass angle reported with the image)."""
    from PIL import Image

    field = THUMB_FIELDS[thumb]
    meta = fetch_image_fields(node_id, f"{field},computed_compass_angle,camera_type", session=session)
    if meta.get("camera_type") not in (None, "spherical", "equirectangular"):
        raise ValueError(f"camera_type {meta.get('camera_type')!r} is not equirectangular")
    url = meta.get(field)
    if not url:
        raise ValueError(f"no {field}")
    r = session.get(url, timeout=60)  # signed CDN URL: no auth header
    r.raise_for_status()
    with Image.open(io.BytesIO(r.content)) as img:
        arr = np.asarray(img.convert("RGB"))
    if abs(arr.shape[1] / arr.shape[0] - 2.0) > 0.05:
        raise ValueError(f"pano is {arr.shape[1]}x{arr.shape[0]}, not 2:1 equirectangular")
    compass = meta.get("computed_compass_angle")
    return arr, r.content, None if compass is None else float(compass)


def render_location(loc_id: str, args, session_for) -> dict:
    from PIL import Image

    g = PanoGraph.from_json(graph_path(loc_id))
    hs = headings(args.headings)
    zooms = [float(z) for z in args.zooms.split(",")]
    index = {"loc_id": loc_id, "fov_deg": args.fov, "size": args.size, "headings": hs, "zooms": zooms,
             "thumb": args.thumb, "views": {}, "missing_nodes": {}}

    def one_node(node_id):
        node = g.nodes[node_id]
        try:
            pano, raw, compass = download_pano(node_id, args.thumb, session_for())
        except Exception as e:
            return node_id, None, f"{type(e).__name__}: {e}"[:200]
        pano_heading = compass if compass is not None else node.compass_deg
        if pano_heading is None:
            return node_id, None, "no compass angle"
        out = []
        for z in zooms:
            for h in hs:
                view = equirect_to_perspective(pano, h, pano_heading, args.fov / z, args.size)
                buf = io.BytesIO()
                Image.fromarray(view).save(buf, format="JPEG", quality=args.quality)
                out.append((view_id(node_id, h, z), h, z, buf.getvalue()))
        return node_id, (pano_heading, out, raw if args.keep_pano else None), None

    VIEWS.mkdir(parents=True, exist_ok=True)
    final = views_path(loc_id)
    tmp = final.with_suffix(".zip.tmp")
    with ThreadPoolExecutor(args.workers) as pool, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zf:
        for node_id, res, err in pool.map(one_node, sorted(g.nodes)):
            if res is None:
                index["missing_nodes"][node_id] = err
                continue
            pano_heading, views, raw = res
            for vid, h, z, data in views:
                zf.writestr(f"{vid}.jpg", data)
                index["views"][vid] = {"node": node_id, "heading": h, "zoom": z}
            if raw is not None:
                zf.writestr(f"pano/{node_id}.jpg.raw", raw)  # not an IMAGE_EXT, so the embedder skips it
            index.setdefault("pano_heading", {})[node_id] = pano_heading
        zf.writestr("views.json", json.dumps(index, indent=1))
    os.replace(tmp, final)
    return {"loc_id": loc_id, "n_views": len(index["views"]), "missing": len(index["missing_nodes"]), "n_nodes": len(g)}


def apply_missing(loc_id: str, missing: dict[str, str], min_nodes: int) -> str:
    """Trim the graph to its largest connected set of rendered nodes, or drop the location.

    Rewrites graphs/<loc>.json and appends a manifest row: status "ok" with fresh stats, or
    "render_failed" when fewer than `min_nodes` connected nodes survive (ok_locations() then
    excludes it, and build_graphs.py --target-ok backfills from new seeds). The old graph is
    kept inside the meta's "pruned" record only as counts; the zip is left as is.
    """
    path = graph_path(loc_id)
    g = PanoGraph.from_json(path)
    meta = read_graph_meta(path)
    row = dict(latest_manifest()[loc_id])
    row.update(t=time.time(), render_missing=len(missing), n_nodes_before_render=len(g))
    kept = prune_to_rendered(g, missing, min_nodes)
    if kept is None:
        row["status"] = "render_failed"
        row["error"] = f"{len(missing)}/{len(g)} panos unavailable; < {min_nodes} connected nodes left"
        append_jsonl(MANIFEST, row)
        return f"render_failed ({row['error']})"
    if len(kept) == len(g):
        return "no change"
    seed = meta.get("seed", {})
    stats = graph_stats(kept, seed.get("lat", 0.0), seed.get("lon", 0.0))
    meta["stats"] = stats
    meta["pruned"] = {"missing": len(missing), "nodes_before": len(g), "nodes_after": len(kept)}
    kept.to_json(path, meta=meta)
    row.update(stats)
    append_jsonl(MANIFEST, row)
    return f"trimmed to {len(kept)}/{len(g)} nodes, {stats['n_junctions']} junctions"


def contact_sheet(loc_id: str, n_nodes: int = 4) -> Path:
    """One row per node, one column per zoom-1 heading, with each column's heading and the
    node's neighbour bearings in the label. Eyeball it: views pointing along an edge bearing
    should look down a road. That checks the pano compass convention."""
    from PIL import Image, ImageDraw

    g = PanoGraph.from_json(graph_path(loc_id))
    with zipfile.ZipFile(views_path(loc_id)) as zf:
        idx = json.loads(zf.read("views.json"))
        hs = idx["headings"]
        nodes = [n for n in sorted(g.nodes, key=lambda n: -len(g.edges.get(n, {}))) if n not in idx["missing_nodes"]][:n_nodes]
        tile, pad = 160, 22
        sheet = Image.new("RGB", (tile * len(hs), (tile + pad) * len(nodes)), "white")
        draw = ImageDraw.Draw(sheet)
        for r, n in enumerate(nodes):
            nb = ", ".join(f"{b:.0f}" for _, b in g.neighbors(n))
            draw.text((4, r * (tile + pad) + 4), f"node {n}  neighbour bearings: {nb}", fill="black")
            for c, h in enumerate(hs):
                with Image.open(io.BytesIO(zf.read(f"{view_id(n, h, 1.0)}.jpg"))) as im:
                    sheet.paste(im.resize((tile, tile)), (c * tile, r * (tile + pad) + pad))
                draw.text((c * tile + 4, r * (tile + pad) + pad + 4), f"{h:.0f}", fill="yellow")
    out = VIEWS / f"{loc_id}_sheet.jpg"
    sheet.save(out, quality=85)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headings", type=int, default=8, help="views per node per zoom, evenly spaced from north")
    ap.add_argument("--fov", type=float, default=90.0, help="horizontal FOV in degrees at zoom 1")
    ap.add_argument("--zooms", default="1", help="comma-separated zoom levels, e.g. 1,2")
    ap.add_argument("--size", type=int, default=384, help="square output size in px (StreetCLIP crops to 336)")
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--thumb", choices=sorted(THUMB_FIELDS), default="2048")
    ap.add_argument("--keep-pano", action="store_true")
    ap.add_argument("--workers", type=int, default=8, help="parallel pano downloads per location")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default="0/1", help="i/n: render every n-th location, to run n processes at once")
    ap.add_argument("--redo", action="store_true", help="re-render locations that already have a zip")
    ap.add_argument("--contact-sheet", action="store_true", help="also write views/<loc>_sheet.jpg for checking")
    ap.add_argument("--min-nodes", type=int, default=25,
                    help="drop a location (render_failed) if fewer connected rendered nodes remain")
    ap.add_argument("--fix-missing", action="store_true",
                    help="only trim/drop already-rendered locations that have missing nodes; no downloads")
    args = ap.parse_args()

    import requests

    local = threading.local()

    def session_for():
        if not hasattr(local, "s"):
            local.s = requests.Session()
        return local.s

    if args.fix_missing:
        for loc in ok_locations():
            if not views_path(loc).exists():
                continue
            with zipfile.ZipFile(views_path(loc)) as zf:
                missing = json.loads(zf.read("views.json"))["missing_nodes"]
            if missing:
                print(f"{loc}: {apply_missing(loc, missing, args.min_nodes)}")
        return

    try:
        mapillary_token()
    except RuntimeError as e:
        sys.exit(str(e))
    locs = [l for l in ok_locations() if args.redo or not views_path(l).exists()]
    i, n = map(int, args.shard.split("/"))
    locs = [l for l in locs if int(l) % n == i]
    locs = locs[: args.limit] if args.limit else locs
    print(f"{len(locs)} locations to render")
    for k, loc in enumerate(locs, 1):
        t0 = time.time()
        res = render_location(loc, args, session_for)
        msg = f"[{k}/{len(locs)}] {loc}: {res['n_views']} views, {res['missing']}/{res['n_nodes']} nodes missing, {time.time() - t0:.0f}s"
        if res["missing"]:
            with zipfile.ZipFile(views_path(loc)) as zf:
                missing = json.loads(zf.read("views.json"))["missing_nodes"]
            outcome = apply_missing(loc, missing, args.min_nodes)
            msg += f" [{outcome}]"
            if outcome.startswith("render_failed"):
                print(msg, flush=True)
                continue
        if args.contact_sheet:
            msg += f" -> {contact_sheet(loc)}"
        print(msg, flush=True)


if __name__ == "__main__":
    main()
