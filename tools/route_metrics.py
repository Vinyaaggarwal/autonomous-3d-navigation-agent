"""Deterministic route metrics and bidirectional 0.02 m distinctness checks."""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from models.schemas import Route, RouteMetrics, Scene
from tools.geometry import (
    TOLERANCE,
    PointLike,
    route_length,
    route_min_clearance,
    sample_route_points,
    to_vec,
)


def calculate_route_metrics(
    route: Union[Route, Sequence[PointLike]],
    scene: Scene,
) -> RouteMetrics:
    """Compute deterministic RouteMetrics reported to three decimal places."""
    if isinstance(route, Route):
        waypoints = [wp.to_numpy() for wp in route.waypoints]
    else:
        waypoints = [to_vec(wp) for wp in route]

    length_m = round(route_length(waypoints), 3)
    raw_clearance = route_min_clearance(waypoints, scene.obstacles)
    min_clearance_m = round(raw_clearance if raw_clearance != float("inf") else 999999.0, 3)
    max_alt = round(max(float(wp[2]) for wp in waypoints), 3)

    return RouteMetrics(
        length_m=length_m,
        min_clearance_m=min_clearance_m,
        waypoint_count=len(waypoints),
        max_altitude_m=max_alt,
    )


def _directed_max_min_distance(pts_a: np.ndarray, pts_b: np.ndarray, chunk_size: int = 256) -> float:
    """Compute max_{a in pts_a} min_{b in pts_b} ||a - b|| using chunked NumPy operations."""
    max_min_sq = 0.0
    for start in range(0, len(pts_a), chunk_size):
        chunk = pts_a[start : start + chunk_size]
        diff = chunk[:, None, :] - pts_b[None, :, :]
        sq_dists = np.sum(diff * diff, axis=2)
        min_sq = np.min(sq_dists, axis=1)
        chunk_max = float(np.max(min_sq))
        if chunk_max > max_min_sq:
            max_min_sq = chunk_max
    return float(np.sqrt(max_min_sq))


def routes_are_distinct(
    route_a: Union[Route, Sequence[PointLike]],
    route_b: Union[Route, Sequence[PointLike]],
    min_separation: float = 1.5,
    sample_interval: float = 0.02,
    tol: float = TOLERANCE,
) -> tuple[bool, float]:
    """Check whether two routes are distinct in both directions.

    Two routes are distinct iff at least one sampled point (every 0.02 m) of route A
    is >= 1.5 m from every sampled point of route B, AND vice versa.
    Returns (is_distinct, min_directional_separation_m).
    """
    wps_a = route_a.waypoints if isinstance(route_a, Route) else route_a
    wps_b = route_b.waypoints if isinstance(route_b, Route) else route_b

    pts_a = sample_route_points(wps_a, interval=sample_interval)
    pts_b = sample_route_points(wps_b, interval=sample_interval)

    d_ab = _directed_max_min_distance(pts_a, pts_b)
    d_ba = _directed_max_min_distance(pts_b, pts_a)
    min_dir = min(d_ab, d_ba)
    return (min_dir >= min_separation - tol), round(min_dir, 3)
