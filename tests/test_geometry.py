"""Unit tests for deterministic 3D geometry engine."""

import math
import numpy as np
import pytest

from models.schemas import Obstacle
from tools.geometry import (
    euclidean_distance,
    point_inside_bounds,
    point_to_box_distance,
    route_min_clearance,
    route_min_distance_to_obstacle,
    sample_route_points,
    segment_inside_bounds,
    segment_to_box_distance,
)


def test_euclidean_distance():
    assert euclidean_distance([0, 0, 0], [3, 4, 0]) == pytest.approx(5.0)
    assert euclidean_distance([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)


def test_point_to_box_distance():
    bmin, bmax = [4, 3, 0], [6, 7, 5]
    assert point_to_box_distance([5, 5, 2], bmin, bmax) == pytest.approx(0.0)
    assert point_to_box_distance([4, 5, 2], bmin, bmax) == pytest.approx(0.0)
    assert point_to_box_distance([3.5, 5, 2], bmin, bmax) == pytest.approx(0.5)
    assert point_to_box_distance([3, 2, 0], bmin, bmax) == pytest.approx(math.sqrt(2.0))


def test_segment_to_box_distance_continuous():
    bmin, bmax = [4, 3, 0], [6, 7, 5]
    # Segment passes straight through the box even though endpoints are far away
    assert segment_to_box_distance([0, 5, 2], [10, 5, 2], bmin, bmax) == pytest.approx(0.0)
    # Segment grazes at y=2.5 (0.5 m away from y=3)
    assert segment_to_box_distance([0, 2.5, 2], [10, 2.5, 2], bmin, bmax) == pytest.approx(0.5)
    # Diagonal segment passing near corner (4, 3, 5)
    # Segment from (3, 3, 6) to (5, 3, 4) passes through (4, 3, 5)!
    assert segment_to_box_distance([3, 3, 6], [5, 3, 4], bmin, bmax) == pytest.approx(0.0, abs=1e-9)
    # Degenerate zero-length segment
    assert segment_to_box_distance([3.5, 5, 2], [3.5, 5, 2], bmin, bmax) == pytest.approx(0.5)


def test_bounds_validation():
    bmin, bmax = [0, 0, 0], [10, 10, 10]
    assert point_inside_bounds([0, 0, 0], bmin, bmax)
    assert point_inside_bounds([10, 10, 10], bmin, bmax)
    assert not point_inside_bounds([-0.01, 5, 5], bmin, bmax)
    assert segment_inside_bounds([1, 5, 2], [9, 5, 2], bmin, bmax)
    assert not segment_inside_bounds([1, 5, 2], [10.1, 5, 2], bmin, bmax)


def test_route_min_clearance_and_sampling():
    obs = [Obstacle(id="O1", min=[4, 3, 0], max=[6, 7, 5])]
    wps = [[1, 5, 2], [3.5, 2.5, 2], [6.5, 2.5, 2], [9, 5, 2]]
    assert route_min_distance_to_obstacle(wps, obs[0].min, obs[0].max) == pytest.approx(0.5)
    assert route_min_clearance(wps, obs) == pytest.approx(0.5)

    pts = sample_route_points([[0, 0, 0], [1, 0, 0]], interval=0.02)
    assert pts.shape[0] >= 51
    assert np.allclose(pts[0], [0, 0, 0])
    assert np.allclose(pts[-1], [1, 0, 0])
