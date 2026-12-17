"""Result and error Pydantic models matching schema/result.schema.json."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from models.schemas import RouteMetrics


ResultStatus = Literal["ok", "partial", "infeasible", "not_found", "error"]


class ValidatedRoute(BaseModel):
    """A mathematically validated and ranked route."""

    rank: int = Field(..., ge=1)
    route_id: str
    strategy: str
    waypoints: list[list[float]]
    metrics: RouteMetrics


class RejectedRoute(BaseModel):
    """A candidate route rejected by the deterministic validator."""

    waypoints: list[list[float]]
    strategy: str = "default"
    rejection_reason: str
    length_m: Optional[float] = None
    min_clearance_m: Optional[float] = None
    validation_details: dict[str, Any] = Field(default_factory=dict)


class Shortfall(BaseModel):
    """Explanation when fewer than 3 distinct valid routes are found."""

    kind: Literal["proven", "budget_exhausted"]
    reason: str


class ErrorInfo(BaseModel):
    """Structured error information for status='error'."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class PlanningResult(BaseModel):
    """Top-level result JSON written by the application."""

    status: ResultStatus
    scene_id: Optional[str] = None
    preference: Optional[str] = None
    routes: list[ValidatedRoute] = Field(default_factory=list)
    recommended_route: Optional[ValidatedRoute] = None
    rejected_routes: list[RejectedRoute] = Field(default_factory=list)
    attempts: int = Field(default=0, ge=0)
    explanation: str = ""
    shortfall: Optional[Shortfall] = None
    error: Optional[ErrorInfo] = None
    constraints: Optional[dict[str, Any]] = None
