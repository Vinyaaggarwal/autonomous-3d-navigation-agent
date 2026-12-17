"""Core Pydantic schemas for scenes, geometry, routes, and agent constraints."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator


class Point3D(BaseModel):
    """Three-dimensional coordinate."""

    x: float
    y: float
    z: float

    @model_validator(mode="before")
    @classmethod
    def _coerce_point(cls, value: Any) -> Any:
        if isinstance(value, cls):
            return value
        if isinstance(value, (list, tuple)):
            if len(value) != 3:
                raise ValueError(f"Point3D must have exactly 3 coordinates, got {len(value)}")
            return {"x": value[0], "y": value[1], "z": value[2]}
        if isinstance(value, np.ndarray):
            if value.shape != (3,):
                raise ValueError(f"Point3D numpy array must have shape (3,), got {value.shape}")
            return {"x": float(value[0]), "y": float(value[1]), "z": float(value[2])}
        if isinstance(value, dict):
            return value
        raise ValueError(f"Cannot parse Point3D from {type(value).__name__}")

    @field_validator("x", "y", "z")
    @classmethod
    def _check_finite(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val):
            raise ValueError("Point3D coordinates must be finite numbers")
        return val

    def to_list(self) -> list[float]:
        """Return coordinates as [x, y, z]."""
        return [float(self.x), float(self.y), float(self.z)]

    def to_tuple(self) -> tuple[float, float, float]:
        """Return coordinates as (x, y, z)."""
        return (float(self.x), float(self.y), float(self.z))

    def to_numpy(self) -> np.ndarray:
        """Return coordinates as a float64 numpy array of shape (3,)."""
        return np.array([self.x, self.y, self.z], dtype=np.float64)


class Obstacle(BaseModel):
    """Axis-aligned rectangular 3D obstacle defined by min and max corners."""

    id: Optional[str] = None
    min: Point3D
    max: Point3D

    @model_validator(mode="after")
    def _check_min_le_max(self) -> Obstacle:
        if self.min.x > self.max.x or self.min.y > self.max.y or self.min.z > self.max.z:
            raise ValueError(
                f"Obstacle min {self.min.to_list()} must be <= max {self.max.to_list()} on all axes"
            )
        return self


class Bounds(BaseModel):
    """3D axis-aligned operating bounds."""

    min: Point3D
    max: Point3D

    @model_validator(mode="before")
    @classmethod
    def _coerce_bounds(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return {"min": value[0], "max": value[1]}
        return value

    @model_validator(mode="after")
    def _check_min_le_max(self) -> Bounds:
        if self.min.x > self.max.x or self.min.y > self.max.y or self.min.z > self.max.z:
            raise ValueError(
                f"Bounds min {self.min.to_list()} must be <= max {self.max.to_list()} on all axes"
            )
        return self


PreferenceType = Literal["shortest", "greatest_clearance"]


def normalize_preference(value: str) -> PreferenceType:
    """Normalize user preference string into canonical enum."""
    v = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if v in {"shortest", "short", "min_distance", "min_length", "distance", "length"}:
        return "shortest"
    if v in {"greatest_clearance", "max_clearance", "clearance", "safest", "safe"}:
        return "greatest_clearance"
    raise ValueError(f"Unsupported preference '{value}'. Expected 'shortest' or 'greatest_clearance'.")


class Scene(BaseModel):
    """Complete 3D navigation scene specification."""

    id: str = Field(..., min_length=1)
    bounds: Bounds
    start: Point3D
    goal: Point3D
    max_altitude: float
    max_distance: float = Field(..., gt=0.0)
    clearance: float = Field(..., ge=0.0)
    obstacles: list[Obstacle] = Field(default_factory=list)
    preference: PreferenceType = "shortest"

    @field_validator("preference", mode="before")
    @classmethod
    def _norm_pref(cls, v: Any) -> PreferenceType:
        if v is None:
            return "shortest"
        return normalize_preference(str(v))

    @field_validator("max_altitude", "max_distance", "clearance")
    @classmethod
    def _check_finite_scalar(cls, v: float) -> float:
        val = float(v)
        if not math.isfinite(val):
            raise ValueError("Numeric scene parameters must be finite")
        return val

    @model_validator(mode="after")
    def _check_altitude_vs_bounds(self) -> Scene:
        if self.max_altitude < self.bounds.min.z:
            raise ValueError(
                f"max_altitude ({self.max_altitude}) cannot be below bounds.min.z ({self.bounds.min.z})"
            )
        return self


class Route(BaseModel):
    """A candidate 3D polyline route."""

    waypoints: list[Point3D] = Field(..., min_length=2)
    strategy: str = "default"
    route_id: Optional[str] = None

    def to_point_lists(self) -> list[list[float]]:
        """Return waypoints as a list of [x, y, z] lists."""
        return [wp.to_list() for wp in self.waypoints]


class RouteMetrics(BaseModel):
    """Deterministic metrics computed for a route."""

    length_m: float = Field(..., ge=0.0)
    min_clearance_m: float = Field(..., ge=0.0)
    waypoint_count: int = Field(..., ge=2)
    max_altitude_m: float


class AgentConstraints(BaseModel):
    """Active planning constraints maintained across agent turns and sessions."""

    scene_id: str
    bounds: Bounds
    start: Point3D
    goal: Point3D
    max_altitude: float
    max_distance: float = Field(..., gt=0.0)
    clearance: float = Field(..., ge=0.0)
    obstacles: list[Obstacle] = Field(default_factory=list)
    preference: PreferenceType = "shortest"
    scene_dir: Optional[str] = None

    @classmethod
    def from_scene(cls, scene: Scene, scene_dir: Optional[str] = None) -> AgentConstraints:
        """Create AgentConstraints from a Scene model."""
        return cls(
            scene_id=scene.id,
            bounds=scene.bounds,
            start=scene.start,
            goal=scene.goal,
            max_altitude=scene.max_altitude,
            max_distance=scene.max_distance,
            clearance=scene.clearance,
            obstacles=scene.obstacles,
            preference=scene.preference,
            scene_dir=scene_dir,
        )

    def to_scene(self) -> Scene:
        """Convert active constraints back into a Scene model."""
        return Scene(
            id=self.scene_id,
            bounds=self.bounds,
            start=self.start,
            goal=self.goal,
            max_altitude=self.max_altitude,
            max_distance=self.max_distance,
            clearance=self.clearance,
            obstacles=self.obstacles,
            preference=self.preference,
        )


class PlanningRequest(BaseModel):
    """Structured CLI / API planning request."""

    scene_path: str
    request_text: str = Field(..., min_length=1)
    out_path: str
    session_path: Optional[str] = None
