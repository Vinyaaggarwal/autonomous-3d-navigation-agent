"""Unit tests for deterministic route generation, distinctness, and ranking."""

import json
from pathlib import Path

from models.schemas import Route, Scene
from tools.route_generator import generate_routes, prove_infeasibility
from tools.route_metrics import calculate_route_metrics, routes_are_distinct
from tools.route_ranker import rank_routes
from tools.route_validator import validate_route

DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


def _load_scene(name: str) -> Scene:
    return Scene.model_validate(json.loads((DATASETS_DIR / name).read_text(encoding="utf-8")))


def test_single_obstacle_multiple_distinct_routes():
    scene = _load_scene("case_a.json")
    collected = []
    for strat in ("visibility_graph", "lateral_left", "lateral_right", "vertical_high"):
        for r in generate_routes(scene, strategy=strat, existing_routes=[x for x, _ in collected]):
            if validate_route(r, scene).is_valid:
                if all(routes_are_distinct(r, ex)[0] for ex, _ in collected):
                    collected.append((r, calculate_route_metrics(r, scene)))
    assert len(collected) >= 3
    ranked = rank_routes(collected[:3], "shortest")
    assert ranked[0].metrics.length_m <= ranked[1].metrics.length_m <= ranked[2].metrics.length_m


def test_multiple_obstacles_and_vertical_detour():
    scene_b = _load_scene("case_b.json")
    routes = generate_routes(scene_b, strategy="lateral_left")
    assert routes
    assert any(validate_route(r, scene_b).is_valid for r in routes)

    scene_a = _load_scene("case_a.json")
    v_routes = generate_routes(scene_a, strategy="vertical_high")
    assert v_routes
    assert any(validate_route(r, scene_a).is_valid and max(w.z for w in r.waypoints) > 5.0 for r in v_routes)


def test_infeasibility_proof_on_case_c():
    scene_c = _load_scene("case_c.json")
    proven, reason = prove_infeasibility(scene_c)
    assert proven
    assert "infeasible" in reason.lower()


def test_ranking_tie_breaking_within_1mm():
    r1 = Route(waypoints=[[0, 0, 0], [5, 0, 0], [10, 0, 0]], strategy="s1")
    r2 = Route(waypoints=[[0, 0, 0], [10, 0, 0]], strategy="s2")
    scene = Scene(
        id="tie",
        bounds={"min": [0, -5, 0], "max": [10, 5, 5]},
        start=[0, 0, 0],
        goal=[10, 0, 0],
        max_altitude=5.0,
        max_distance=20.0,
        clearance=0.5,
        obstacles=[],
        preference="shortest",
    )
    m1 = calculate_route_metrics(r1, scene)
    m2 = calculate_route_metrics(r2, scene)
    ranked = rank_routes([(r1, m1), (r2, m2)], "shortest")
    # Same length and clearance, fewer waypoints wins (r2 has 2 waypoints vs 3)
    assert ranked[0].strategy == "s2"


def test_routes_are_distinct_bidirectional():
    r_a = Route(waypoints=[[0, 0, 0], [10, 0, 0]])
    r_b_close = Route(waypoints=[[0, 0, 0], [5, 1.0, 0], [10, 0, 0]])
    r_c_far = Route(waypoints=[[0, 0, 0], [5, 2.0, 0], [10, 0, 0]])

    ok_close, sep_close = routes_are_distinct(r_a, r_b_close)
    assert not ok_close
    assert sep_close < 1.5

    ok_far, sep_far = routes_are_distinct(r_a, r_c_far)
    assert ok_far
    assert sep_far >= 1.5

