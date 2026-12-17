"""H0b stage: OCR the full-resolution horizon band of every pano at a set of locations.

For each node: fetch the *original* equirect pano (signed CDN URL, streamed, never stored),
cap it at --max-width px, cut the +45..-30 deg elevation band, run multi-script OCR
(georl.symbolic.ocr) and write one JSON row per node:

    {"node", "orig_w", "W", "H", "pano_heading", "boxes": [{"xyxy", "yaw", "elev",
     "w_deg", "h_deg", "reader", "text", "conf", "reads", "crop"}], "t_dl", "t_ocr", "error"}

Box coordinates are in the capped pano's pixels (x may run past W across the seam).
"reads" keeps every recogniser's read with conf >= 0.1, so the reader choice can be redone
offline. Crops of boxes with a confident read go to ocr/<loc>_crops.zip for auditing.

Locations come from the same calibration / evaluation split as baseline_study.py:

    uv run --extra embed --extra ocr python scripts/phase2/ocr_panos.py --split calib --n 30
    uv run --extra embed --extra ocr python scripts/phase2/ocr_panos.py --split eval

Resumable per location: <loc>.jsonl only appears once the location is complete.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import threading
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OCR, graph_path, split_locations  # noqa: E402

from georl.envs.mapillary_graph import PanoGraph, fetch_image_fields, mapillary_token  # noqa: E402
from georl.symbolic.ocr import Band, MultiScriptOCR, choose_read, pixel_to_direction  # noqa: E402

FIELDS = "thumb_original_url,computed_compass_angle,width,height,camera_type"


def fetch_band(node, session, max_width: int, band: Band) -> dict:
    """Download the original pano, cap its width, return the band as RGB uint8 + metadata."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # 10560 x 5280 originals trip PIL's decompression-bomb guard
    t0 = time.time()
    meta = fetch_image_fields(node.id, FIELDS, session=session)
    if meta.get("camera_type") not in (None, "spherical", "equirectangular"):
        raise ValueError(f"camera_type {meta.get('camera_type')!r}")
    url = meta.get("thumb_original_url")
    if not url:
        raise ValueError("no thumb_original_url")
    r = session.get(url, timeout=120)  # signed CDN URL: no auth header
    r.raise_for_status()
    with Image.open(io.BytesIO(r.content)) as img:
        ow, oh = img.size
        if abs(ow / oh - 2.0) > 0.05:
            raise ValueError(f"pano is {ow}x{oh}, not 2:1")
        if ow > max_width:
            img.draft("RGB", (max_width, max_width // 2))  # fast JPEG downscale at decode time
            img = img.convert("RGB").resize((max_width, max_width // 2), Image.Resampling.LANCZOS)
        else:
            img = img.convert("RGB")
        W, H = img.size
        r0, r1 = band.rows(H)
        arr = np.asarray(img.crop((0, r0, W, r1)))
    compass = meta.get("computed_compass_angle")
    heading = float(compass) if compass is not None else node.compass_deg
    if heading is None:
        raise ValueError("no compass angle")
    return {"band": arr, "r0": r0, "W": W, "H": H, "orig_w": ow, "pano_heading": heading,
            "bytes": len(r.content), "t_dl": time.time() - t0}


def crop_jpeg(band: np.ndarray, xyxy, pad: int = 6, max_h: int = 96, max_w: int = 640) -> bytes:
    from PIL import Image

    W = band.shape[1]
    x0, y0, x1, y1 = (int(round(v)) for v in xyxy)
    cols = np.arange(x0 - pad, x1 + pad) % W
    rows = np.clip(np.arange(y0 - pad, y1 + pad), 0, band.shape[0] - 1)
    img = Image.fromarray(band[np.ix_(rows, cols)])
    s = min(1.0, max_h / img.height, max_w / img.width)
    if s < 1.0:
        img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def ocr_node(ocr: MultiScriptOCR, got: dict, crop_conf: float, crops: dict, node_id: str) -> list[dict]:
    band, r0, W, H, ph = got["band"], got["r0"], got["W"], got["H"], got["pano_heading"]
    deg = 360.0 / W
    out = []
    for i, b in enumerate(ocr.read_band(band)):
        x0, y0, x1, y1 = b["xyxy"]
        reader, text, conf = choose_read(b["reads"])
        yaw, elev = pixel_to_direction((x0 + x1) / 2, r0 + (y0 + y1) / 2, W, H, ph)
        row = {"xyxy": [round(x0, 1), round(r0 + y0, 1), round(x1, 1), round(r0 + y1, 1)],
               "yaw": round(yaw, 2), "elev": round(elev, 2),
               "w_deg": round((x1 - x0) * deg, 2), "h_deg": round((y1 - y0) * deg, 2),
               "reader": reader, "text": text, "conf": round(conf, 4),
               "reads": {k: [t, round(c, 4)] for k, (t, c) in b["reads"].items() if c >= 0.1 and t.strip()},
               "crop": None}
        if conf >= crop_conf and sum(ch.isalnum() for ch in text) >= 2:
            name = f"{node_id}_{i:03d}.jpg"
            crops[name] = crop_jpeg(band, b["xyxy"])
            row["crop"] = name
        out.append(row)
    return out


def process_location(loc: str, ocr: MultiScriptOCR, pool: ThreadPoolExecutor, session_for, args) -> dict:
    g = PanoGraph.from_json(graph_path(loc))
    band = Band(args.top_deg, args.bottom_deg)
    nodes = sorted(g.nodes)
    rows, crops = [], {}
    todo = deque(nodes)
    inflight: deque = deque()

    def submit():
        while todo and len(inflight) < args.prefetch:
            nid = todo.popleft()
            inflight.append((nid, pool.submit(lambda n=g.nodes[nid]: fetch_band(n, session_for(), args.max_width, band))))

    submit()
    n_err, nbytes = 0, 0
    while inflight:
        nid, fut = inflight.popleft()
        submit()
        try:
            got = fut.result()
        except Exception as e:  # noqa: BLE001 - recorded per node, the location continues
            rows.append({"node": nid, "error": f"{type(e).__name__}: {e}"[:200]})
            n_err += 1
            continue
        t = time.time()
        boxes = ocr_node(ocr, got, args.crop_conf, crops, nid)
        rows.append({"node": nid, "orig_w": got["orig_w"], "W": got["W"], "H": got["H"],
                     "pano_heading": got["pano_heading"], "band_rows": [got["r0"], got["r0"] + got["band"].shape[0]],
                     "boxes": boxes, "t_dl": round(got["t_dl"], 2), "t_ocr": round(time.time() - t, 2),
                     "error": None})
        nbytes += got["bytes"]

    OCR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OCR / f"{loc}_crops.zip", "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in crops.items():
            zf.writestr(name, data)
    part = OCR / f"{loc}.jsonl.part"
    with open(part, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"loc": loc, **r}, ensure_ascii=False) + "\n")
    part.replace(OCR / f"{loc}.jsonl")
    n_boxes = sum(len(r.get("boxes") or []) for r in rows)
    return {"nodes": len(nodes), "errors": n_err, "boxes": n_boxes, "crops": len(crops), "MB": nbytes / 1e6}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["calib", "eval", "all"], required=True)
    ap.add_argument("--n", type=int, default=None, help="first N locations of the split (permutation order)")
    ap.add_argument("--locs", nargs="*", help="explicit location ids instead of a split")
    ap.add_argument("--max-width", type=int, default=5760, help="cap on pano width (16 px/deg)")
    ap.add_argument("--top-deg", type=float, default=45.0)
    ap.add_argument("--bottom-deg", type=float, default=-30.0)
    ap.add_argument("--crop-conf", type=float, default=0.3, help="save audit crops for reads at least this confident")
    ap.add_argument("--workers", type=int, default=4, help="parallel pano downloads")
    ap.add_argument("--prefetch", type=int, default=6, help="max panos downloaded ahead of the GPU")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        mapillary_token()
    except RuntimeError as e:
        sys.exit(str(e))

    from georl.envs.mapillary_env import MapillaryWorld

    if args.locs:
        locs = list(args.locs)
    else:
        calib, ev = split_locations(MapillaryWorld(head_seed=0).loc_ids)
        locs = {"calib": calib, "eval": ev, "all": calib + ev}[args.split]
        locs = locs[: args.n] if args.n else locs
    todo = [l for l in locs if args.redo or not (OCR / f"{l}.jsonl").exists()]
    print(f"{len(locs)} locations selected, {len(todo)} to OCR", flush=True)
    if not todo:
        return

    import requests

    local = threading.local()

    def session_for():
        if not hasattr(local, "s"):
            local.s = requests.Session()
        return local.s

    ocr = MultiScriptOCR()
    with ThreadPoolExecutor(args.workers) as pool:
        for k, loc in enumerate(todo, 1):
            t0 = time.time()
            res = process_location(loc, ocr, pool, session_for, args)
            print(f"[{k}/{len(todo)}] {loc}: {res['nodes']} nodes ({res['errors']} errors), {res['boxes']} boxes, "
                  f"{res['crops']} crops, {res['MB']:.0f} MB, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
