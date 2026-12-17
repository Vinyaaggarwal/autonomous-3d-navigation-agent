"""Independent deterministic route validation tool."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

from pydantic import BaseModel, Field

from models.schemas import Point3D, Route, Scene
from tools.geometry import (
    TOLERANCE,
    PointLike,
    euclidean_distance,
    route_length,
    route_min_clearance,
    segment_inside_bounds,
    segment_to_box_distance,
    to_vec,
)

MAX_WAYPOINTS: int = 30


class ValidationResult(BaseModel):
    """Structured result of deterministic route validation."""

    is_valid: bool
    rejection_reason: Optional[str] = None
    length_m: float
    min_clearance_m: float
    validation_details: dict[str, Any] = Field(default_factory=dict)


def validate_route(
    route: Union[Route, Sequence[PointLike]],
    scene: Scene,
) -> ValidationResult:
    """Validate a candidate route against all geometric and operational constraints."""
    if isinstance(route, Route):
        waypoints = [wp.to_numpy() for wp in route.waypoints]
    else:
        waypoints = [to_vec(wp) for wp in route]

    wp_count = len(waypoints)
    total_len = route_length(waypoints) if wp_count >= 2 else 0.0
    raw_clearance = route_min_clearance(waypoints, scene.obstacles) if wp_count >= 1 else 0.0
    # Keep JSON-safe finite clearance when no obstacles are present
    safe_clearance = raw_clearance if raw_clearance != float("inf") else 999999.0

    details: dict[str, Any] = {
        "waypoint_count": wp_count,
        "max_waypoints": MAX_WAYPOINTS,
        "length_m": round(total_len, 3),
        "max_distance_m": round(scene.max_distance, 3),
        "min_clearance_m": round(safe_clearance, 3),
        "required_clearance_m": round(scene.clearance, 3),
        "max_altitude_m": round(max((float(w[2]) for w in waypoints), default=0.0), 3),
        "allowed_max_altitude_m": round(scene.max_altitude, 3),
    }

    # 1. Waypoint count check
    if wp_count < 2 or wp_count > MAX_WAYPOINTS:
        return ValidationResult(
            is_valid=False,
            rejection_reason=f"Waypoint count {wp_count} outside allowed range [2, {MAX_WAYPOINTS}].",
            length_m=round(total_len, 3),
            min_clearance_m=round(safe_clearance, 3),
            validation_details=details,
        )

    # 2. Start & Goal checks
    if euclidean_distance(waypoints[0], scene.start) > TOLERANCE:
        return ValidationResult(
            is_valid=False,
            rejection_reason=f"First waypoint {waypoints[0].tolist()} does not match start {scene.start.to_list()}.",
            length_m=round(total_len, 3),
            min_clearance_m=round(safe_clearance, 3),
            validation_details=details,
        )

    if euclidean_distance(waypoints[-1], scene.goal) > TOLERANCE:
        return ValidationResult(
            is_valid=False,
            rejection_reason=f"Last waypoint {waypoints[-1].tolist()} does not match goal {scene.goal.to_list()}.",
            length_m=round(total_len, 3),
            min_clearance_m=round(safe_clearance, 3),
            validation_details=details,
        )

    # 3. Bounds check on every segment
    for idx in range(wp_count - 1):
        if not segment_inside_bounds(waypoints[idx], waypoints[idx + 1], scene.bounds.min, scene.bounds.max, tol=TOLERANCE):
            return ValidationResult(
                is_valid=False,
                rejection_reason=f"Segment {idx} ({waypoints[idx].tolist()} -> {waypoints[idx+1].tolist()}) exits operating bounds.",
                length_m=round(total_len, 3),
                min_clearance_m=round(safe_clearance, 3),
                validation_details=details,
            )

    # 4. Altitude check on every segment (linear in z, so checking endpoints checks entire segment)
    for idx, wp in enumerate(waypoints):
        if float(wp[2]) > scene.max_altitude + TOLERANCE:
            return ValidationResult(
                is_valid=False,
                rejection_reason=f"Waypoint {idx} altitude {wp[2]:.3f} m exceeds max_altitude {scene.max_altitude:.3f} m.",
                length_m=round(total_len, 3),
                min_clearance_m=round(safe_clearance, 3),
                validation_details=details,
            )

    # 5. Obstacle clearance check on every segment
    for idx in range(wp_count - 1):
        for obs_idx, obs in enumerate(scene.obstacles):
            dist = segment_to_box_distance(waypoints[idx], waypoints[idx + 1], obs.min, obs.max)
            if dist < scene.clearance - TOLERANCE:
                obs_label = obs.id or f"obstacle_{obs_idx}"
                return ValidationResult(
                    is_valid=False,
                    rejection_reason=(
                        f"Segment {idx} violates clearance from {obs_label}: "
                        f"min distance {dist:.6f} m < required {scene.clearance:.3f} m."
                    ),
                    length_m=round(total_len, 3),
                    min_clearance_m=round(safe_clearance, 3),
                    validation_details=details,
                )

    # 6. Maximum distance check
    if total_len > scene.max_distance + TOLERANCE:
        return ValidationResult(
            is_valid=False,
            rejection_reason=f"Route length {total_len:.3f} m exceeds max_distance {scene.max_distance:.3f} m.",
            length_m=round(total_len, 3),
            min_clearance_m=round(safe_clearance, 3),
            validation_details=details,
        )

    return ValidationResult(
        is_valid=True,
        rejection_reason=None,
        length_m=round(total_len, 3),
        min_clearance_m=round(safe_clearance, 3),
        validation_details=details,
    )
