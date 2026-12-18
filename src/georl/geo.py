"""Distances and small geometry helpers on the Earth.

- ``geodesic_km`` (WGS-84 ellipsoid, via geopy) is the reference distance used for
  scoring, matching GeoGuesser Bench.
- ``haversine_km`` / ``pairwise_haversine_km`` are fast vectorised spherical
  approximations (error < 0.5%), used inside decoders and shaping where we need
  distances between many candidate points and many geocells.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from geopy.distance import geodesic

EARTH_RADIUS_KM = 6371.0088  # IUGG mean radius


class LatLon(NamedTuple):
    lat: float
    lon: float


def geodesic_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """WGS-84 geodesic distance between two (lat, lon) points, in km."""
    return float(geodesic((a[0], a[1]), (b[0], b[1])).km)


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Broadcasts over numpy arrays."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0)))


def pairwise_haversine_km(points_a, points_b) -> np.ndarray:
    """(N, 2) x (M, 2) arrays of (lat, lon) -> (N, M) matrix of distances in km."""
    a = np.asarray(points_a, dtype=float).reshape(-1, 2)
    b = np.asarray(points_b, dtype=float).reshape(-1, 2)
    return haversine_km(a[:, None, 0], a[:, None, 1], b[None, :, 0], b[None, :, 1])


def initial_bearing_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Compass bearing (0 = north, 90 = east) of the great circle from a to b."""
    lat1, lon1, lat2, lon2 = map(np.radians, (a[0], a[1], b[0], b[1]))
    x = np.sin(lon2 - lon1) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return float(np.degrees(np.arctan2(x, y)) % 360.0)


def destination(origin: tuple[float, float], bearing_deg: float, distance_km: float) -> LatLon:
    """Point reached from origin along the great circle with initial `bearing_deg`, after `distance_km` (sphere)."""
    lat1, lon1, brg = np.radians(origin[0]), np.radians(origin[1]), np.radians(bearing_deg)
    d = distance_km / EARTH_RADIUS_KM
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(brg))
    lon2 = lon1 + np.arctan2(np.sin(brg) * np.sin(d) * np.cos(lat1), np.cos(d) - np.sin(lat1) * np.sin(lat2))
    return LatLon(float(np.degrees(lat2)), float((np.degrees(lon2) + 180.0) % 360.0 - 180.0))


def offset_m(origin: tuple[float, float], north_m: float, east_m: float) -> LatLon:
    """Point displaced from origin by small north/east offsets in metres (local flat-Earth approx)."""
    dlat = np.degrees(north_m / (EARTH_RADIUS_KM * 1000.0))
    dlon = np.degrees(east_m / (EARTH_RADIUS_KM * 1000.0 * np.cos(np.radians(origin[0]))))
    lon = (origin[1] + dlon + 180.0) % 360.0 - 180.0
    return LatLon(float(origin[0] + dlat), float(lon))
