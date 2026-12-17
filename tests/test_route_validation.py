"""Unit tests for deterministic route validation."""

import pytest

from models.schemas import Obstacle, Route, Scene
from tools.route_validator import validate_route


def _make_scene() -> Scene:
    return Scene(
        id="test_scene",
        bounds={"min": [0, 0, 0], "max": [10, 10, 10]},
        start=[1, 5, 2],
        goal=[9, 5, 2],
        max_altitude=9.0,
        max_distance=30.0,
        clearance=0.5,
        obstacles=[Obstacle(id="O1", min=[4, 3, 0], max=[6, 7, 5])],
        preference="shortest",
    )


def test_valid_route_and_exact_clearance():
    scene = _make_scene()
    # Exact 0.5 m clearance at y = 2.5
    route = Route(waypoints=[[1, 5, 2], [3.5, 2.5, 2], [6.5, 2.5, 2], [9, 5, 2]])
    res = validate_route(route, scene)
    assert res.is_valid
    assert res.min_clearance_m == pytest.approx(0.5, abs=1e-3)


def test_obstacle_intersection_rejected():
    scene = _make_scene()
    route = Route(waypoints=[[1, 5, 2], [9, 5, 2]])
    res = validate_route(route, scene)
    assert not res.is_valid
    assert "clearance" in (res.rejection_reason or "").lower()


def test_insufficient_clearance_rejected():
    scene = _make_scene()
    route = Route(waypoints=[[1, 5, 2], [3.5, 2.6, 2], [6.5, 2.6, 2], [9, 5, 2]])
    res = validate_route(route, scene)
    assert not res.is_valid
    assert "clearance" in (res.rejection_reason or "").lower()


def test_excessive_distance_rejected():
    scene = _make_scene()
    scene.max_distance = 10.0
    route = Route(waypoints=[[1, 5, 2], [3.5, 2.5, 2], [6.5, 2.5, 2], [9, 5, 2]])
    res = validate_route(route, scene)
    assert not res.is_valid
    assert "max_distance" in (res.rejection_reason or "").lower()


def test_invalid_start_or_goal_rejected():
    scene = _make_scene()
    bad_start = Route(waypoints=[[1.1, 5, 2], [3.5, 2.5, 2], [9, 5, 2]])
    assert not validate_route(bad_start, scene).is_valid

    bad_goal = Route(waypoints=[[1, 5, 2], [3.5, 2.5, 2], [8.9, 5, 2]])
    assert not validate_route(bad_goal, scene).is_valid


def test_excessive_waypoints_and_altitude_rejected():
    scene = _make_scene()
    wps = [[1, 5, 2]] + [[1 + i * 0.2, 2.0, 2] for i in range(1, 30)] + [[9, 5, 2]]
    assert len(wps) == 31
    assert not validate_route(Route(waypoints=wps), scene).is_valid

    high_route = Route(waypoints=[[1, 5, 2], [5, 5, 9.5], [9, 5, 2]])
    res_alt = validate_route(high_route, scene)
    assert not res_alt.is_valid
    assert "altitude" in (res_alt.rejection_reason or "").lower()
