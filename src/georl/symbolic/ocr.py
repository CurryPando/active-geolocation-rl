"""Multi-script OCR over the horizon band of an equirectangular pano (EasyOCR, GPU).

Why a band of the full-resolution pano rather than the rendered 384 px views: at 384 px per
90 deg (4.3 px/deg) street text is a few pixels tall and unreadable. Originals run
2880-10560 px wide (8-29 px/deg). Signs sit near the horizon, where equirect distortion is
small, so the band from +45 deg to -30 deg elevation is OCR'd directly, in overlapping tiles
so the detector never downsamples.

One script-agnostic text detector (CRAFT) runs once; every detected box is then read by one
recogniser per script family and the most confident read is kept (with a Latin preference
for Latin text, since only the Latin model knows the diacritics, and a homoglyph guard
against Latin signs read as Cyrillic). Not covered by EasyOCR 1.7.2: Greek, Hebrew,
Georgian, Armenian, Khmer, Lao, Sinhala, Myanmar, Ethiopic; Tamil's model fails to load.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .clues import cyrillic_is_homoglyph, script_counts

LATIN_LANGS = ["en", "fr", "de", "es", "pt", "it", "pl", "tr", "vi", "cs", "ro", "hu", "sv", "da", "no", "nl",
               "lt", "lv", "et", "sk", "sl", "hr", "id", "ms", "tl", "is", "sq", "az", "uz", "af", "sw", "cy",
               "ga", "mt", "rs_latin", "bs", "oc", "mi", "la"]
READERS: dict[str, list[str]] = {
    "latin": LATIN_LANGS,
    "cyrillic": ["ru", "uk", "be", "bg", "rs_cyrillic", "mn", "en"],
    "arabic": ["ar", "fa", "ur", "en"],
    "devanagari": ["hi", "mr", "ne", "en"],
    "bengali": ["bn", "as", "en"],
    "thai": ["th", "en"],
    "ch_sim": ["ch_sim", "en"],
    "ch_tra": ["ch_tra", "en"],
    "japanese": ["ja", "en"],
    "korean": ["ko", "en"],
    "telugu": ["te", "en"],
    "kannada": ["kn", "en"],
}


# ------------------------------------------------------------------ geometry
@dataclass(frozen=True)
class Band:
    """Rows [r0, r1) of an H-row equirect pano: elevations from `top_deg` down to `bottom_deg`."""

    top_deg: float = 45.0
    bottom_deg: float = -30.0

    def rows(self, H: int) -> tuple[int, int]:
        r0 = int(math.floor((0.5 - self.top_deg / 180.0) * H))
        r1 = int(math.ceil((0.5 - self.bottom_deg / 180.0) * H))
        return max(r0, 0), min(r1, H)


def pixel_to_direction(x: float, y: float, W: int, H: int, pano_heading_deg: float) -> tuple[float, float]:
    """(world yaw deg in [0, 360), elevation deg) of pano pixel (x, y); inverse of pano_render's mapping."""
    yaw = (pano_heading_deg + ((x + 0.5) / W - 0.5) * 360.0) % 360.0
    elev = (0.5 - (y + 0.5) / H) * 180.0
    return yaw, elev


def in_view(yaw: float, elev: float, heading_deg: float, fov_deg: float = 90.0) -> bool:
    """Is world direction (yaw, elev) inside the pitch-0 pinhole view at `heading_deg`?"""
    d = math.radians(((yaw - heading_deg + 180.0) % 360.0) - 180.0)
    e = math.radians(elev)
    z = math.cos(e) * math.cos(d)
    if z <= 0:
        return False
    t = math.tan(math.radians(fov_deg / 2))
    return abs(math.cos(e) * math.sin(d) / z) <= t and abs(math.sin(e) / z) <= t


def tile_spans(W: int, max_core: int = 1600, overlap: int = 192) -> list[tuple[int, int, int]]:
    """(core_start, core_end, overlap) per tile; cores partition [0, W) and tiles wrap around."""
    n = max(1, math.ceil(W / max_core))
    edges = [round(i * W / n) for i in range(n + 1)]
    return [(edges[i], edges[i + 1], overlap) for i in range(n)]


def wrap_columns(img: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Columns [start, stop) of a 360-degree image, wrapping across the seam."""
    W = img.shape[1]
    return np.take(img, np.arange(start, stop) % W, axis=1)


# ------------------------------------------------------------------ reader choice
def choose_read(reads: dict[str, tuple[str, float]], latin_margin: float = 0.1) -> tuple[str, str, float]:
    """(reader, text, conf) for one box from every recogniser's (text, conf).

    Most confident read wins, except: a pure-Latin winner from a non-Latin model defers to
    the Latin model when that is within `latin_margin` (it has the diacritics), and a
    homoglyph-only Cyrillic read defers to the Latin read.
    """
    if not reads:
        return "", "", 0.0
    best = max(reads, key=lambda k: reads[k][1])
    text, conf = reads[best]
    lat = reads.get("latin")
    if lat is not None and best != "latin":
        sc = script_counts(text)
        only_latin = set(sc) <= {"LATIN"}
        if (only_latin and lat[1] >= conf - latin_margin) or (best == "cyrillic" and cyrillic_is_homoglyph(text)):
            return "latin", lat[0], lat[1]
    return best, text, conf


def _box_xyxy(box: Any) -> tuple[float, float, float, float]:
    pts = np.asarray(box, dtype=np.float64).reshape(-1, 2)
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


# ------------------------------------------------------------------ OCR engine
class MultiScriptOCR:
    """Detect once, recognise with every script family's model, keep the best read per box."""

    def __init__(self, readers: dict[str, list[str]] | None = None, gpu: bool = True,
                 det_kw: dict[str, Any] | None = None, rec_batch: int = 32):
        import easyocr

        readers = READERS if readers is None else readers
        self.det = easyocr.Reader(readers["latin"], gpu=gpu, verbose=False)
        self.rec = {"latin": self.det}
        for k, langs in readers.items():
            if k != "latin":
                self.rec[k] = easyocr.Reader(langs, gpu=gpu, detector=False, verbose=False)
        self.det_kw = {"min_size": 10, "text_threshold": 0.7, "low_text": 0.4, "link_threshold": 0.4,
                       "mag_ratio": 1.0, **(det_kw or {})}
        self.rec_batch = rec_batch

    def detect(self, rgb: np.ndarray) -> tuple[list, list]:
        h, w = rgb.shape[:2]
        hl, fl = self.det.detect(rgb, canvas_size=max(h, w) + 32, **self.det_kw)
        return list(hl[0]), list(fl[0])

    def recognise(self, grey: np.ndarray, hl: list, fl: list) -> list[dict[str, Any]]:
        """Per box: xyxy in `grey` coords and {reader: (text, conf)}. Boxes are matched across
        readers by their returned coordinates (EasyOCR re-sorts boxes top to bottom)."""
        boxes: dict[tuple, dict[str, Any]] = {}
        for name, r in self.rec.items():
            res = r.recognize(grey, horizontal_list=hl, free_list=fl, batch_size=self.rec_batch,
                              detail=1, paragraph=False)
            for box, text, conf in res:
                xyxy = _box_xyxy(box)
                key = tuple(round(v) for v in xyxy)
                b = boxes.setdefault(key, {"xyxy": xyxy, "reads": {}})
                b["reads"][name] = (str(text), float(conf))
        return list(boxes.values())

    def read_band(self, band_rgb: np.ndarray, max_core: int = 1600, overlap: int = 192) -> list[dict[str, Any]]:
        """OCR a 360-degree band in wrapping tiles. Returns boxes in band pixel coords
        (x may exceed W for boxes that straddle the seam) with every reader's read."""
        import cv2

        W = band_rgb.shape[1]
        out = []
        for c0, c1, ov in tile_spans(W, max_core, overlap):
            tile = wrap_columns(band_rgb, c0 - ov, c1 + ov)
            hl, fl = self.detect(np.ascontiguousarray(tile))
            keep_h = [b for b in hl if c0 - ov + (b[0] + b[1]) / 2 >= c0 and c0 - ov + (b[0] + b[1]) / 2 < c1]
            keep_f = []
            for b in fl:
                x0, _, x1, _ = _box_xyxy(b)
                if c0 <= c0 - ov + (x0 + x1) / 2 < c1:
                    keep_f.append(b)
            if not keep_h and not keep_f:
                continue
            grey = cv2.cvtColor(np.ascontiguousarray(tile), cv2.COLOR_RGB2GRAY)
            for b in self.recognise(grey, keep_h, keep_f):
                x0, y0, x1, y1 = b["xyxy"]
                shift = c0 - ov
                if x0 + shift < 0:
                    shift += W
                b["xyxy"] = (x0 + shift, y0, x1 + shift, y1)
                out.append(b)
        return out
