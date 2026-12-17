"""Deterministic 3D geometry engine with exact continuous segment-to-AABB distance."""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Union

import numpy as np

from models.schemas import Obstacle, Point3D

TOLERANCE: float = 1e-6
PointLike = Union[Point3D, Sequence[float], np.ndarray]


def to_vec(point: PointLike) -> np.ndarray:
    """Convert a Point3D, sequence, or ndarray into a float64 numpy array of shape (3,)."""
    if isinstance(point, Point3D):
        return np.array([point.x, point.y, point.z], dtype=np.float64)
    arr = np.asarray(point, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"Expected 3D point, got shape {arr.shape}")
    return arr


def euclidean_distance(p1: PointLike, p2: PointLike) -> float:
    """Calculate the Euclidean distance between two 3D points."""
    v1 = to_vec(p1)
    v2 = to_vec(p2)
    return float(np.linalg.norm(v2 - v1))


def point_to_box_distance(point: PointLike, box_min: PointLike, box_max: PointLike) -> float:
    """Calculate the exact Euclidean distance from a 3D point to an axis-aligned bounding box."""
    p = to_vec(point)
    bmin = to_vec(box_min)
    bmax = to_vec(box_max)
    dx = max(bmin[0] - p[0], 0.0, p[0] - bmax[0])
    dy = max(bmin[1] - p[1], 0.0, p[1] - bmax[1])
    dz = max(bmin[2] - p[2], 0.0, p[2] - bmax[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def segment_to_box_distance(
    p1: PointLike,
    p2: PointLike,
    box_min: PointLike,
    box_max: PointLike,
) -> float:
    """Calculate the exact continuous minimum distance between a 3D line segment and an AABB.

    Uses analytical piecewise-quadratic minimization over t in [0, 1] partitioned at the
    axis-plane crossings of P(t) = p1 + t * (p2 - p1).
    """
    a = to_vec(p1)
    b = to_vec(p2)
    bmin = to_vec(box_min)
    bmax = to_vec(box_max)
    d = b - a

    if float(np.dot(d, d)) <= 1e-24:
        return point_to_box_distance(a, bmin, bmax)

    breakpoints = [0.0, 1.0]
    for axis in range(3):
        if abs(d[axis]) > 1e-15:
            t_low = (bmin[axis] - a[axis]) / d[axis]
            t_high = (bmax[axis] - a[axis]) / d[axis]
            if 0.0 < t_low < 1.0:
                breakpoints.append(float(t_low))
            if 0.0 < t_high < 1.0:
                breakpoints.append(float(t_high))

    breakpoints.sort()
    # Deduplicate very close breakpoints
    unique_bp = [breakpoints[0]]
    for t in breakpoints[1:]:
        if t - unique_bp[-1] > 1e-12:
            unique_bp.append(t)

    min_sq = float("inf")
    for k in range(len(unique_bp) - 1):
        t0 = unique_bp[k]
        t1 = unique_bp[k + 1]
        t_mid = 0.5 * (t0 + t1)
        p_mid = a + t_mid * d

        # Build quadratic f(t) = qa * t^2 + qb * t + qc on [t0, t1]
        qa = 0.0
        qb = 0.0
        qc = 0.0
        for axis in range(3):
            if p_mid[axis] < bmin[axis]:
                # (bmin - (a + d*t)) = (-d)*t + (bmin - a)
                u = -d[axis]
                v = bmin[axis] - a[axis]
            elif p_mid[axis] > bmax[axis]:
                # ((a + d*t) - bmax) = d*t + (a - bmax)
                u = d[axis]
                v = a[axis] - bmax[axis]
            else:
                continue
            qa += u * u
            qb += 2.0 * u * v
            qc += v * v

        candidates = [t0, t1]
        if qa > 1e-18:
            t_star = -qb / (2.0 * qa)
            if t0 < t_star < t1:
                candidates.append(t_star)

        for tc in candidates:
            val = qa * tc * tc + qb * tc + qc
            if val < min_sq:
                min_sq = val

    return math.sqrt(max(0.0, min_sq))


def point_inside_bounds(
    point: PointLike,
    bounds_min: PointLike,
    bounds_max: PointLike,
    tol: float = TOLERANCE,
) -> bool:
    """Return True if the point lies inside or within `tol` of the operating bounds."""
    p = to_vec(point)
    bmin = to_vec(bounds_min)
    bmax = to_vec(bounds_max)
    return bool(
        np.all(p >= bmin - tol) and np.all(p <= bmax + tol)
    )


def segment_inside_bounds(
    p1: PointLike,
    p2: PointLike,
    bounds_min: PointLike,
    bounds_max: PointLike,
    tol: float = TOLERANCE,
) -> bool:
    """Return True if the entire line segment lies inside the convex bounds AABB."""
    return point_inside_bounds(p1, bounds_min, bounds_max, tol=tol) and point_inside_bounds(
        p2, bounds_min, bounds_max, tol=tol
    )


def route_min_distance_to_obstacle(
    waypoints: Sequence[PointLike],
    box_min: PointLike,
    box_max: PointLike,
) -> float:
    """Calculate the minimum continuous distance from a route to a single obstacle box."""
    if len(waypoints) < 2:
        if len(waypoints) == 1:
            return point_to_box_distance(waypoints[0], box_min, box_max)
        raise ValueError("Route must contain at least one waypoint")

    min_dist = float("inf")
    for idx in range(len(waypoints) - 1):
        d = segment_to_box_distance(waypoints[idx], waypoints[idx + 1], box_min, box_max)
        if d < min_dist:
            min_dist = d
    return min_dist


def route_min_clearance(
    waypoints: Sequence[PointLike],
    obstacles: Iterable[Obstacle],
) -> float:
    """Calculate the minimum continuous distance from a route to all obstacles."""
    obs_list = list(obstacles)
    if not obs_list:
        return float("inf")
    min_dist = float("inf")
    for obs in obs_list:
        d = route_min_distance_to_obstacle(waypoints, obs.min, obs.max)
        if d < min_dist:
            min_dist = d
    return min_dist


def route_length(waypoints: Sequence[PointLike]) -> float:
    """Calculate total Euclidean length of a polyline route."""
    if len(waypoints) < 2:
        return 0.0
    total = 0.0
    for idx in range(len(waypoints) - 1):
        total += euclidean_distance(waypoints[idx], waypoints[idx + 1])
    return total


def sample_route_points(
    waypoints: Sequence[PointLike],
    interval: float = 0.02,
) -> np.ndarray:
    """Sample points along a route at intervals of at most `interval` metres."""
    if interval <= 0.0:
        raise ValueError("Sampling interval must be positive")
    if len(waypoints) == 0:
        return np.empty((0, 3), dtype=np.float64)
    vecs = [to_vec(wp) for wp in waypoints]
    if len(vecs) == 1:
        return np.array([vecs[0]], dtype=np.float64)

    sampled: list[np.ndarray] = []
    for idx in range(len(vecs) - 1):
        a = vecs[idx]
        b = vecs[idx + 1]
        seg_len = float(np.linalg.norm(b - a))
        if seg_len <= 1e-12:
            if idx == 0:
                sampled.append(a)
            continue
        steps = max(1, int(math.ceil(seg_len / interval)))
        t_vals = np.linspace(0.0, 1.0, steps, endpoint=False)
        for t in t_vals:
            sampled.append(a + t * (b - a))
    sampled.append(vecs[-1])
    return np.vstack(sampled)
