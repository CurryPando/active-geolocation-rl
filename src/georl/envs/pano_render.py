"""Render pinhole (perspective) views from an equirectangular 360-degree panorama.

Heading convention: world compass headings, degrees clockwise from north. The
panorama's centre column faces `pano_heading_deg` (Mapillary's computed compass
angle for that pano). Column u of a W-wide pano faces

    pano_heading_deg + (u / W - 0.5) * 360.

ASSUMPTION TO CHECK on live data: Mapillary's compass angle refers to the pano's
centre column. `scripts/phase2/render_views.py --contact-sheet` makes a sheet per
location so this can be eyeballed (a view toward a sequence neighbour should look
down the road).

Pure numpy (bilinear sampling, horizontal wrap), so no scipy / OpenCV dependency.
"""

from __future__ import annotations

import numpy as np


def view_rays(size: int, fov_deg: float, heading_deg: float, pitch_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """World (yaw_deg, elevation_deg) of every pixel of a size x size pinhole view."""
    f = (size / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    c = (size - 1) / 2.0
    xs = np.arange(size) - c
    x, y = np.meshgrid(xs, xs)  # x right, y down
    # camera frame: x right, y up, z forward
    d = np.stack([x, -y, np.full_like(x, f)], axis=-1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    p = np.radians(pitch_deg)  # rotate about the x axis (positive = look up)
    dy = d[..., 1] * np.cos(p) + d[..., 2] * np.sin(p)
    dz = -d[..., 1] * np.sin(p) + d[..., 2] * np.cos(p)
    dx = d[..., 0]
    yaw = np.degrees(np.arctan2(dx, dz)) + heading_deg
    elev = np.degrees(np.arcsin(np.clip(dy, -1.0, 1.0)))
    return yaw, elev


def equirect_to_perspective(
    pano: np.ndarray,
    heading_deg: float,
    pano_heading_deg: float = 0.0,
    fov_deg: float = 90.0,
    size: int = 384,
    pitch_deg: float = 0.0,
) -> np.ndarray:
    """Sample a size x size pinhole view looking at world `heading_deg` from an H x W x C equirect pano."""
    pano = np.asarray(pano)
    gray = pano.ndim == 2
    if gray:
        pano = pano[..., None]
    h, w = pano.shape[:2]
    yaw, elev = view_rays(size, fov_deg, heading_deg, pitch_deg)
    u = (((yaw - pano_heading_deg) / 360.0 + 0.5) % 1.0) * w - 0.5  # pixel-centre coordinates
    v = (0.5 - elev / 180.0) * h - 0.5
    v = np.clip(v, 0, h - 1)
    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)
    fu, fv = (u - u0)[..., None], (v - v0)[..., None]
    u0w, u1w = u0 % w, (u0 + 1) % w
    v1 = np.minimum(v0 + 1, h - 1)
    src = pano.astype(np.float32)
    top = src[v0, u0w] * (1 - fu) + src[v0, u1w] * fu
    bot = src[v1, u0w] * (1 - fu) + src[v1, u1w] * fu
    out = top * (1 - fv) + bot * fv
    if np.issubdtype(pano.dtype, np.integer):
        out = np.clip(np.rint(out), 0, np.iinfo(pano.dtype).max).astype(pano.dtype)
    return out[..., 0] if gray else out


def headings(n: int, offset_deg: float = 0.0) -> list[float]:
    """n evenly spaced world headings starting at offset_deg."""
    return [round((offset_deg + k * 360.0 / n) % 360.0, 3) for k in range(n)]


def view_id(node_id: str, heading_deg: float, zoom: float) -> str:
    """Stable image id for a cached view (zip member stem). E.g. '1234_h045_z1'."""
    z = f"{zoom:g}".replace(".", "p")
    return f"{node_id}_h{int(round(heading_deg)) % 360:03d}_z{z}"


def parse_view_id(vid: str) -> tuple[str, int, float]:
    node, h, z = vid.rsplit("_", 2)
    return node, int(h[1:]), float(z[1:].replace("p", "."))


__all__ = ["equirect_to_perspective", "headings", "parse_view_id", "view_id", "view_rays"]
