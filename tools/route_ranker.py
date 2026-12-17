"""Deterministic route ranking according to user preference."""

from __future__ import annotations

from typing import Sequence

from models.result_models import ValidatedRoute
from models.schemas import PreferenceType, Route, RouteMetrics


def _lexicographic_key(route: Route) -> tuple[tuple[float, float, float], ...]:
    """Deterministic tie-breaker based on waypoint coordinates."""
    return tuple((round(wp.x, 6), round(wp.y, 6), round(wp.z, 6)) for wp in route.waypoints)


def rank_routes(
    candidates: Sequence[tuple[Route, RouteMetrics]],
    preference: PreferenceType,
) -> list[ValidatedRoute]:
    """Rank validated routes according to `preference`.

    Primary metrics within 0.001 m (3 decimal places) are considered tied.
    - shortest: length_m asc, min_clearance_m desc, waypoint_count asc, lexicographic waypoints
    - greatest_clearance: min_clearance_m desc, length_m asc, waypoint_count asc, lexicographic waypoints
    """
    def sort_key(item: tuple[Route, RouteMetrics]) -> tuple:
        route, metrics = item
        length_bucket = round(metrics.length_m, 3)
        clearance_bucket = round(metrics.min_clearance_m, 3)
        lex = _lexicographic_key(route)
        if preference == "greatest_clearance":
            return (-clearance_bucket, length_bucket, metrics.waypoint_count, lex)
        return (length_bucket, -clearance_bucket, metrics.waypoint_count, lex)

    sorted_items = sorted(candidates, key=sort_key)
    ranked: list[ValidatedRoute] = []
    for idx, (route, metrics) in enumerate(sorted_items, start=1):
        ranked.append(
            ValidatedRoute(
                rank=idx,
                route_id=route.route_id or f"route_{idx}",
                strategy=route.strategy,
                waypoints=route.to_point_lists(),
                metrics=RouteMetrics(
                    length_m=round(metrics.length_m, 3),
                    min_clearance_m=round(metrics.min_clearance_m, 3),
                    waypoint_count=metrics.waypoint_count,
                    max_altitude_m=round(metrics.max_altitude_m, 3),
                ),
            )
        )
    return ranked
