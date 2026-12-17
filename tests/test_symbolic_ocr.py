"""OCR band geometry and reader choice (no EasyOCR needed)."""

import numpy as np

from georl.envs.pano_render import equirect_to_perspective
from georl.symbolic.ocr import Band, choose_read, in_view, pixel_to_direction, tile_spans, wrap_columns


def test_band_rows():
    assert Band(45, -30).rows(2880) == (720, 1920)
    assert Band(90, -90).rows(100) == (0, 100)


def test_pixel_direction_matches_renderer():
    # a bright dot at a known pano pixel must appear at the centre of the view aimed at it
    W, H, ph = 720, 360, 37.0
    pano = np.zeros((H, W), dtype=np.uint8)
    x, y = 500, 150
    pano[y - 1 : y + 2, x - 1 : x + 2] = 255
    yaw, elev = pixel_to_direction(x, y, W, H, ph)
    assert in_view(yaw, elev, yaw)
    view = equirect_to_perspective(pano, yaw, ph, fov_deg=20, size=41, pitch_deg=elev)
    cy, cx = np.unravel_index(np.argmax(view), view.shape)
    assert abs(cy - 20) <= 1 and abs(cx - 20) <= 1


def test_in_view_frustum():
    assert in_view(10, 0, 0) and in_view(350, 0, 0)
    assert not in_view(50, 0, 0) and not in_view(180, 0, 0)
    assert in_view(0, 40, 0) and not in_view(0, 50, 0)
    assert not in_view(44, 44, 0)  # inside both half-angles separately, outside the frustum corner


def test_tiles_partition_and_wrap():
    spans = tile_spans(5760, max_core=1600, overlap=192)
    assert len(spans) == 4 and spans[0][0] == 0 and spans[-1][1] == 5760
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    img = np.arange(10)[None, :].repeat(2, 0)
    assert wrap_columns(img, -2, 3)[0].tolist() == [8, 9, 0, 1, 2]


def test_choose_read():
    # most confident non-Latin read wins when it really is non-Latin
    assert choose_read({"latin": ("x", 0.1), "korean": ("부천", 0.8)})[0] == "korean"
    # a Latin read from a non-Latin model defers to the Latin model (which has diacritics)
    r = choose_read({"latin": ("Łąka", 0.75), "cyrillic": ("Laka", 0.8)})
    assert r[:2] == ("latin", "Łąka")
    # ... unless the Latin model is much less sure
    assert choose_read({"latin": ("Lqka", 0.3), "thai": ("Laka", 0.8)})[0] == "thai"
    # homoglyph-only Cyrillic defers to Latin
    assert choose_read({"latin": ("TAXI", 0.4), "cyrillic": ("ТАХІ", 0.9)})[0] == "latin"
    assert choose_read({}) == ("", "", 0.0)
