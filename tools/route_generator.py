"""Deterministic 3D route generator and mathematical infeasibility prover."""

from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Callable, Optional, Sequence

import numpy as np

from models.schemas import Obstacle, Point3D, Route, Scene
from tools.geometry import (
    TOLERANCE,
    euclidean_distance,
    point_inside_bounds,
    point_to_box_distance,
    route_min_clearance,
    sample_route_points,
    segment_inside_bounds,
    segment_to_box_distance,
)
from tools.route_validator import MAX_WAYPOINTS


AVAILABLE_STRATEGIES: tuple[str, ...] = (
    "visibility_graph",
    "lateral_left",
    "lateral_right",
    "vertical_high",
    "vertical_low",
    "wide_clearance",
    "diverse_astar",
)


def _segment_valid(p1: np.ndarray, p2: np.ndarray, scene: Scene) -> bool:
    """Return True if segment p1->p2 satisfies bounds, altitude, and obstacle clearance."""
    if not segment_inside_bounds(p1, p2, scene.bounds.min, scene.bounds.max, tol=TOLERANCE):
        return False
    if float(p1[2]) > scene.max_altitude + TOLERANCE or float(p2[2]) > scene.max_altitude + TOLERANCE:
        return False
    for obs in scene.obstacles:
        if segment_to_box_distance(p1, p2, obs.min, obs.max) < scene.clearance - TOLERANCE:
            return False
    return True


def _point_valid(p: np.ndarray, scene: Scene) -> bool:
    """Return True if point p satisfies bounds, altitude, and obstacle clearance."""
    if not point_inside_bounds(p, scene.bounds.min, scene.bounds.max, tol=TOLERANCE):
        return False
    if float(p[2]) > scene.max_altitude + TOLERANCE:
        return False
    for obs in scene.obstacles:
        if point_to_box_distance(p, obs.min, obs.max) < scene.clearance - TOLERANCE:
            return False
    return True


def _simplify_path(
    points: list[np.ndarray],
    scene: Scene,
    preserve_clearance: Optional[float] = None,
) -> list[np.ndarray]:
    """Remove unnecessary intermediate waypoints using greedy line-of-sight shortcutting."""
    if len(points) <= 2:
        return points
    simplified = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1:
            if _segment_valid(points[i], points[j], scene):
                if preserve_clearance is not None and scene.obstacles:
                    seg_clr = min(
                        segment_to_box_distance(points[i], points[j], obs.min, obs.max)
                        for obs in scene.obstacles
                    )
                    if seg_clr < preserve_clearance - 0.05:
                        j -= 1
                        continue
                break
            j -= 1
        simplified.append(points[j])
        i = j

    # Ensure <= MAX_WAYPOINTS by subsampling interior points if ever needed
    while len(simplified) > MAX_WAYPOINTS:
        # Remove the interior point that adds the least extra length
        best_idx = 1
        best_delta = float("inf")
        for k in range(1, len(simplified) - 1):
            if _segment_valid(simplified[k - 1], simplified[k + 1], scene):
                delta = (
                    euclidean_distance(simplified[k - 1], simplified[k])
                    + euclidean_distance(simplified[k], simplified[k + 1])
                    - euclidean_distance(simplified[k - 1], simplified[k + 1])
                )
                if delta < best_delta:
                    best_delta = delta
                    best_idx = k
        if best_delta == float("inf"):
            break
        simplified.pop(best_idx)
    return simplified


def _to_route(points: Sequence[np.ndarray], strategy: str) -> Route:
    """Convert numpy waypoints to a Route model."""
    wps = [Point3D(x=round(float(p[0]), 6), y=round(float(p[1]), 6), z=round(float(p[2]), 6)) for p in points]
    return Route(waypoints=wps, strategy=strategy)


def _build_visibility_nodes(scene: Scene, margin: float = 0.05, include_boundary: bool = False) -> list[np.ndarray]:
    """Generate candidate 3D visibility-graph nodes around obstacles, corridors, and bounds."""
    bmin = scene.bounds.min.to_numpy()
    bmax = scene.bounds.max.to_numpy()
    eff_z_max = min(float(bmax[2]), float(scene.max_altitude))
    start = scene.start.to_numpy()
    goal = scene.goal.to_numpy()

    raw_nodes: list[np.ndarray] = [start, goal]
    z_levels = sorted({
        float(start[2]),
        float(goal[2]),
        eff_z_max,
    })

    c = scene.clearance + margin
    for obs in scene.obstacles:
        omin = obs.min.to_numpy()
        omax = obs.max.to_numpy()
        xs = [omin[0] - c, omax[0] + c]
        ys = [omin[1] - c, omax[1] + c]
        zs = [omin[2] - c, omax[2] + c] + z_levels

        for x in xs:
            for y in ys:
                for z in zs:
                    raw_nodes.append(np.array([x, y, z], dtype=np.float64))

        mid_x = 0.5 * (omin[0] + omax[0])
        mid_y = 0.5 * (omin[1] + omax[1])
        raw_nodes.append(np.array([mid_x, mid_y, omax[2] + c], dtype=np.float64))
        raw_nodes.append(np.array([mid_x, mid_y, omin[2] - c], dtype=np.float64))

    # Corridor midpoints between obstacle pairs (handles tight gaps like exact 2*clearance)
    for i in range(len(scene.obstacles)):
        for j in range(i + 1, len(scene.obstacles)):
            o1 = scene.obstacles[i]
            o2 = scene.obstacles[j]
            mx = 0.5 * (max(o1.min.x, o2.min.x) + min(o1.max.x, o2.max.x))
            my = 0.5 * (max(o1.min.y, o2.min.y) + min(o1.max.y, o2.max.y))
            gap_y = 0.5 * (o1.max.y + o2.min.y) if o1.max.y <= o2.min.y else 0.5 * (o2.max.y + o1.min.y)
            gap_x = 0.5 * (o1.max.x + o2.min.x) if o1.max.x <= o2.min.x else 0.5 * (o2.max.x + o1.min.x)
            for z in z_levels:
                raw_nodes.append(np.array([mx, gap_y, z], dtype=np.float64))
                raw_nodes.append(np.array([gap_x, my, z], dtype=np.float64))

    if include_boundary:
        for x in [bmin[0], bmax[0], start[0], goal[0]]:
            for y in [bmin[1], bmax[1], start[1], goal[1]]:
                for z in [bmin[2], eff_z_max, start[2], goal[2]]:
                    raw_nodes.append(np.array([x, y, z], dtype=np.float64))

    # Clamp, filter valid, and deduplicate
    valid_nodes: list[np.ndarray] = [start, goal]
    for p in raw_nodes[2:]:
        clamped = np.array(
            [
                min(max(float(p[0]), float(bmin[0])), float(bmax[0])),
                min(max(float(p[1]), float(bmin[1])), float(bmax[1])),
                min(max(float(p[2]), float(bmin[2])), eff_z_max),
            ],
            dtype=np.float64,
        )
        if not _point_valid(clamped, scene):
            continue
        if any(np.linalg.norm(clamped - existing) < 1e-3 for existing in valid_nodes):
            continue
        valid_nodes.append(clamped)

    return valid_nodes


def _dijkstra_graph(
    nodes: list[np.ndarray],
    scene: Scene,
    edge_cost_fn: Callable[[np.ndarray, np.ndarray], float],
) -> Optional[list[np.ndarray]]:
    """Run Dijkstra on the visibility graph from node 0 (start) to node 1 (goal)."""
    n = len(nodes)
    dist = [float("inf")] * n
    prev = [-1] * n
    dist[0] = 0.0
    pq: list[tuple[float, int]] = [(0.0, 0)]

    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > dist[u]:
            continue
        if u == 1:
            break
        for v in range(n):
            if v == u:
                continue
            if not _segment_valid(nodes[u], nodes[v], scene):
                continue
            cost = edge_cost_fn(nodes[u], nodes[v])
            nd = d_u + cost
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))

    if dist[1] == float("inf"):
        return None
    path: list[np.ndarray] = []
    cur = 1
    while cur != -1:
        path.append(nodes[cur])
        cur = prev[cur]
    path.reverse()
    return path


def _grid_astar(
    scene: Scene,
    edge_cost_fn: Callable[[np.ndarray, np.ndarray], float],
    step: float = 0.5,
) -> Optional[list[np.ndarray]]:
    """3D grid A* search with custom edge cost, followed by start/goal connection."""
    bmin = scene.bounds.min.to_numpy()
    bmax = scene.bounds.max.to_numpy()
    eff_z_max = min(float(bmax[2]), float(scene.max_altitude))
    start = scene.start.to_numpy()
    goal = scene.goal.to_numpy()

    xs = np.arange(bmin[0], bmax[0] + 1e-9, step)
    ys = np.arange(bmin[1], bmax[1] + 1e-9, step)
    zs = np.arange(bmin[2], eff_z_max + 1e-9, step)
    if len(xs) == 0 or len(ys) == 0 or len(zs) == 0:
        return None

    # Snap start and goal to nearest grid indices
    def nearest_idx(arr: np.ndarray, val: float) -> int:
        return int(np.argmin(np.abs(arr - val)))

    s_idx = (nearest_idx(xs, start[0]), nearest_idx(ys, start[1]), nearest_idx(zs, start[2]))
    g_idx = (nearest_idx(xs, goal[0]), nearest_idx(ys, goal[1]), nearest_idx(zs, goal[2]))

    def grid_pt(idx: tuple[int, int, int]) -> np.ndarray:
        return np.array([xs[idx[0]], ys[idx[1]], zs[idx[2]]], dtype=np.float64)

    # 26-connected neighbors
    neighbors = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    g_score: dict[tuple[int, int, int], float] = {s_idx: 0.0}
    came_from: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    pq: list[tuple[float, tuple[int, int, int]]] = [(euclidean_distance(grid_pt(s_idx), goal), s_idx)]
    visited: set[tuple[int, int, int]] = set()

    nx, ny, nz = len(xs), len(ys), len(zs)
    while pq:
        _, cur = heapq.heappop(pq)
        if cur in visited:
            continue
        visited.add(cur)
        if cur == g_idx:
            raw_pts = [goal]
            node = cur
            while node in came_from:
                raw_pts.append(grid_pt(node))
                node = came_from[node]
            raw_pts.append(grid_pt(s_idx))
            raw_pts.append(start)
            raw_pts.reverse()
            # Filter out invalid snap segments if start->s_idx isn't valid
            clean = [start]
            for pt in raw_pts[1:-1]:
                if _point_valid(pt, scene) and np.linalg.norm(pt - clean[-1]) > 1e-6:
                    clean.append(pt)
            clean.append(goal)
            if all(_segment_valid(clean[i], clean[i + 1], scene) for i in range(len(clean) - 1)):
                return clean
            return None

        p_cur = grid_pt(cur)
        for dx, dy, dz in neighbors:
            ni, nj, nk = cur[0] + dx, cur[1] + dy, cur[2] + dz
            if not (0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz):
                continue
            nxt = (ni, nj, nk)
            if nxt in visited:
                continue
            p_nxt = grid_pt(nxt)
            if not _segment_valid(p_cur, p_nxt, scene):
                continue
            tentative = g_score[cur] + edge_cost_fn(p_cur, p_nxt)
            if tentative < g_score.get(nxt, float("inf")):
                g_score[nxt] = tentative
                came_from[nxt] = cur
                h = euclidean_distance(p_nxt, goal)
                heapq.heappush(pq, (tentative + h, nxt))

    return None


def generate_routes(
    scene: Scene,
    strategy: str = "visibility_graph",
    existing_routes: Optional[Sequence[Route]] = None,
    num_candidates: int = 3,
) -> list[Route]:
    """Generate candidate 3D routes using the requested deterministic planning strategy."""
    start = scene.start.to_numpy()
    goal = scene.goal.to_numpy()
    if not _point_valid(start, scene) or not _point_valid(goal, scene):
        return []

    # Direct line check
    candidates: list[Route] = []
    if strategy == "visibility_graph" and _segment_valid(start, goal, scene):
        candidates.append(_to_route([start, goal], strategy))

    # Build directional unit vectors in XY plane relative to start->goal
    sg = goal - start
    sg_xy = np.array([sg[0], sg[1], 0.0], dtype=np.float64)
    xy_norm = float(np.linalg.norm(sg_xy))
    if xy_norm > 1e-9:
        fwd = sg_xy / xy_norm
        left_vec = np.array([-fwd[1], fwd[0], 0.0], dtype=np.float64)
    else:
        left_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    existing_pts: Optional[np.ndarray] = None
    if existing_routes:
        sampled = [sample_route_points(r.waypoints, interval=0.25) for r in existing_routes if len(r.waypoints) >= 2]
        if sampled:
            existing_pts = np.vstack(sampled)

    def make_cost_fn(strat: str) -> Callable[[np.ndarray, np.ndarray], float]:
        def cost_fn(p1: np.ndarray, p2: np.ndarray) -> float:
            base = euclidean_distance(p1, p2)
            mid = 0.5 * (p1 + p2)
            if strat == "lateral_left":
                proj = float(np.dot(mid - start, left_vec))
                return base + (50.0 if proj < -0.1 else 0.0)
            if strat == "lateral_right":
                proj = float(np.dot(mid - start, left_vec))
                return base + (50.0 if proj > 0.1 else 0.0)
            if strat == "vertical_high":
                z_ref = max(float(start[2]), float(goal[2]))
                return base + (40.0 if mid[2] < z_ref + 0.5 else 0.0)
            if strat == "vertical_low":
                z_ref = min(float(start[2]), float(goal[2]))
                return base + (40.0 if mid[2] > z_ref - 0.1 else 0.0)
            if strat == "wide_clearance":
                if not scene.obstacles:
                    return base
                clr = min(segment_to_box_distance(p1, p2, obs.min, obs.max) for obs in scene.obstacles)
                return base * 0.1 + (20.0 / (clr + 0.1) ** 2) * base
            if strat == "diverse_astar" and existing_pts is not None:
                dists = np.linalg.norm(existing_pts - mid, axis=1)
                min_d = float(np.min(dists))
                if min_d < 2.0:
                    return base + (2.5 - min_d) * 30.0
                return base
            return base

        return cost_fn

    cost_fn = make_cost_fn(strategy)

    # Try visibility graph with margin=0.05 and fallback margin=1e-4
    for margin in (0.05, 1e-4):
        nodes = _build_visibility_nodes(scene, margin=margin, include_boundary=(strategy == "wide_clearance"))
        path = _dijkstra_graph(nodes, scene, cost_fn)
        if path is not None:
            preserve_clr = None
            if strategy == "wide_clearance" and scene.obstacles:
                preserve_clr = min(
                    segment_to_box_distance(path[i], path[i + 1], obs.min, obs.max)
                    for i in range(len(path) - 1)
                    for obs in scene.obstacles
                )
            simplified = _simplify_path(path, scene, preserve_clearance=preserve_clr)
            candidates.append(_to_route(simplified, strategy))
            if len(candidates) >= num_candidates:
                return candidates[:num_candidates]

    # Also try 3D grid A* for wide_clearance, diverse_astar, or when visibility graph needs extra diversity
    if strategy in ("wide_clearance", "diverse_astar", "lateral_left", "lateral_right", "vertical_high", "vertical_low"):
        span = max(
            scene.bounds.max.x - scene.bounds.min.x,
            scene.bounds.max.y - scene.bounds.min.y,
            scene.bounds.max.z - scene.bounds.min.z,
        )
        step = max(0.25, min(1.0, span / 20.0))
        grid_path = _grid_astar(scene, cost_fn, step=step)
        if grid_path is not None:
            preserve_clr = None
            if strategy == "wide_clearance" and scene.obstacles:
                preserve_clr = min(
                    segment_to_box_distance(grid_path[i], grid_path[i + 1], obs.min, obs.max)
                    for i in range(len(grid_path) - 1)
                    for obs in scene.obstacles
                )
            simplified = _simplify_path(grid_path, scene, preserve_clearance=preserve_clr)
            candidates.append(_to_route(simplified, strategy))

    return candidates[:num_candidates]


def prove_infeasibility(scene: Scene) -> tuple[bool, str]:
    """Mathematically prove whether a scene is infeasible.

    Returns (True, reason) ONLY when infeasibility is rigorously proven.
    Returns (False, "") if infeasibility cannot be proven.
    """
    start = scene.start.to_numpy()
    goal = scene.goal.to_numpy()

    if not point_inside_bounds(start, scene.bounds.min, scene.bounds.max, tol=TOLERANCE):
        return True, "Start coordinate lies outside the operating bounds."
    if not point_inside_bounds(goal, scene.bounds.min, scene.bounds.max, tol=TOLERANCE):
        return True, "Goal coordinate lies outside the operating bounds."
    if float(start[2]) > scene.max_altitude + TOLERANCE:
        return True, f"Start altitude {start[2]:.3f} m exceeds max_altitude {scene.max_altitude:.3f} m."
    if float(goal[2]) > scene.max_altitude + TOLERANCE:
        return True, f"Goal altitude {goal[2]:.3f} m exceeds max_altitude {scene.max_altitude:.3f} m."

    for idx, obs in enumerate(scene.obstacles):
        label = obs.id or f"obstacle_{idx}"
        if point_to_box_distance(start, obs.min, obs.max) < scene.clearance - TOLERANCE:
            return True, f"Start coordinate violates required clearance ({scene.clearance:.3f} m) from {label}."
        if point_to_box_distance(goal, obs.min, obs.max) < scene.clearance - TOLERANCE:
            return True, f"Goal coordinate violates required clearance ({scene.clearance:.3f} m) from {label}."

    straight_dist = euclidean_distance(start, goal)
    if straight_dist > scene.max_distance + TOLERANCE:
        return (
            True,
            f"Euclidean distance between start and goal ({straight_dist:.3f} m) exceeds max_distance ({scene.max_distance:.3f} m).",
        )

    if not scene.obstacles:
        return False, ""

    # Exact cell-decomposition connectivity proof
    bmin = scene.bounds.min.to_numpy()
    bmax = scene.bounds.max.to_numpy()
    eff_z_max = min(float(bmax[2]), float(scene.max_altitude))
    c = float(scene.clearance)

    def build_axis_planes(axis: int, low: float, high: float) -> list[float]:
        pts = {low, high, float(start[axis]), float(goal[axis])}
        for obs in scene.obstacles:
            omin = obs.min.to_numpy()[axis]
            omax = obs.max.to_numpy()[axis]
            for val in (omin, omax, omin - c, omax + c):
                if low <= val <= high:
                    pts.add(float(val))
        sorted_pts = sorted(pts)
        # Deduplicate close planes
        clean = [sorted_pts[0]]
        for p in sorted_pts[1:]:
            if p - clean[-1] > 1e-6:
                clean.append(p)
        return clean

    xs = build_axis_planes(0, float(bmin[0]), float(bmax[0]))
    ys = build_axis_planes(1, float(bmin[1]), float(bmax[1]))
    zs = build_axis_planes(2, float(bmin[2]), eff_z_max)

    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    if nx <= 0 or ny <= 0 or nz <= 0:
        return True, "Operating volume has zero thickness under current bounds and max_altitude."

    def find_cell(p: np.ndarray) -> tuple[int, int, int]:
        def find_axis(planes: list[float], val: float) -> int:
            for i in range(len(planes) - 1):
                if planes[i] - TOLERANCE <= val <= planes[i + 1] + TOLERANCE:
                    return i
            return 0

        return (find_axis(xs, float(p[0])), find_axis(ys, float(p[1])), find_axis(zs, float(p[2])))

    start_cell = find_cell(start)
    goal_cell = find_cell(goal)

    blocked = np.zeros((nx, ny, nz), dtype=bool)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                corners = [
                    np.array([xs[i + dx], ys[j + dy], zs[k + dz]], dtype=np.float64)
                    for dx in (0, 1)
                    for dy in (0, 1)
                    for dz in (0, 1)
                ]
                for obs in scene.obstacles:
                    max_corner_dist = max(point_to_box_distance(corner, obs.min, obs.max) for corner in corners)
                    if max_corner_dist < c - TOLERANCE:
                        blocked[i, j, k] = True
                        break

    if blocked[start_cell] or blocked[goal_cell]:
        return True, "Start or goal cell is completely inside an obstacle clearance zone."

    # 26-connected BFS over non-blocked cells
    queue: deque[tuple[int, int, int]] = deque([start_cell])
    visited = {start_cell}
    while queue:
        ci, cj, ck = queue.popleft()
        if (ci, cj, ck) == goal_cell:
            return False, ""
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    ni, nj, nk = ci + dx, cj + dy, ck + dz
                    if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz:
                        nxt = (ni, nj, nk)
                        if not blocked[nxt] and nxt not in visited:
                            visited.add(nxt)
                            queue.append(nxt)

    return (
        True,
        "Mathematically proven infeasible: obstacles and their required clearance zones completely separate "
        "the start region from the goal region within the operating bounds and altitude limit.",
    )
