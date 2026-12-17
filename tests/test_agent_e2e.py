"""End-to-end and agent behavior tests (100% offline using StubLLMClient)."""

import json
from pathlib import Path

import jsonschema
import pytest

from agent.agent import NavigationAgent
from agent.llm import StubLLMClient
from models.schemas import Route, Scene
from run import execute_request, main

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "schema" / "result.schema.json").read_text(encoding="utf-8"))
DATASETS = ROOT / "datasets"


def test_e2e_successful_execution_case_a(tmp_path):
    out = tmp_path / "result_a.json"
    log = tmp_path / "log.jsonl"
    res = execute_request(
        scene_path=DATASETS / "case_a.json",
        request_text="Find three routes and recommend the shortest.",
        out_path=out,
        log_path=log,
        provider="stub",
    )
    assert res.status == "ok"
    assert len(res.routes) == 3
    assert res.recommended_route is not None
    assert res.attempts <= 12
    data = json.loads(out.read_text(encoding="utf-8"))
    jsonschema.validate(instance=data, schema=SCHEMA)
    assert log.exists() and len(log.read_text(encoding="utf-8").splitlines()) > 0


def test_e2e_session_persistence_case_b(tmp_path):
    session = tmp_path / "session.json"
    out_a = tmp_path / "res_a.json"
    out_b1 = tmp_path / "res_b1.json"
    out_b2 = tmp_path / "res_b2.json"

    r_a = execute_request(
        scene_path=DATASETS / "case_a.json",
        request_text="Find three routes and recommend the shortest.",
        out_path=out_a,
        session_path=session,
        provider="stub",
    )
    assert r_a.status == "ok"

    r_b1 = execute_request(
        scene_path=DATASETS / "case_a.json",
        request_text="Use case B obstacles and limit altitude to 4 m.",
        out_path=out_b1,
        session_path=session,
        provider="stub",
    )
    assert r_b1.status in ("ok", "partial")
    assert r_b1.constraints["max_altitude"] == 4.0
    assert len(r_b1.constraints["obstacles"]) == 2
    assert r_b1.constraints["max_distance"] == 30.0
    assert r_b1.constraints["clearance"] == 0.5

    r_b2 = execute_request(
        scene_path=DATASETS / "case_a.json",
        request_text="Now find the route with the greatest clearance among the feasible routes.",
        out_path=out_b2,
        session_path=session,
        provider="stub",
    )
    assert r_b2.preference == "greatest_clearance"
    assert r_b2.constraints["max_altitude"] == 4.0
    assert len(r_b2.constraints["obstacles"]) == 2
    assert r_b2.recommended_route is not None
    assert r_b2.recommended_route.metrics.min_clearance_m >= r_b1.recommended_route.metrics.min_clearance_m


def test_e2e_infeasible_case_c(tmp_path):
    out = tmp_path / "result_c.json"
    res = execute_request(
        scene_path=DATASETS / "case_c.json",
        request_text="Find three routes and recommend the shortest.",
        out_path=out,
        provider="stub",
    )
    assert res.status == "infeasible"
    assert res.shortfall is not None
    assert res.shortfall.kind == "proven"
    assert len(res.routes) == 0
    jsonschema.validate(instance=json.loads(out.read_text(encoding="utf-8")), schema=SCHEMA)


def test_e2e_malformed_input(tmp_path):
    bad_scene = tmp_path / "bad.json"
    bad_scene.write_text("{not valid json", encoding="utf-8")
    out = tmp_path / "err.json"
    exit_code = main([
        "--scene", str(bad_scene),
        "--request", "Find three routes.",
        "--out", str(out),
        "--provider", "stub",
    ])
    assert exit_code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["status"] == "error"
    assert data["error"]["code"] == "INVALID_SCENE_INPUT"
    jsonschema.validate(instance=data, schema=SCHEMA)


def test_e2e_invalid_route_rejection_and_retry(tmp_path):
    scene = Scene.model_validate(json.loads((DATASETS / "case_a.json").read_text(encoding="utf-8")))
    call_count = {"gen": 0}

    def failing_once_hook(args, real_fn):
        call_count["gen"] += 1
        if call_count["gen"] == 1:
            raise RuntimeError("Transient tool failure")
        return real_fn(args)

    agent_retry = NavigationAgent(llm_client=StubLLMClient(), tool_hooks={"generate_routes": failing_once_hook})
    res = agent_retry.run(scene=scene, scene_dir=str(DATASETS), user_request="Find three routes and recommend the shortest.")
    assert res.status == "ok"
    assert len(res.routes) == 3

    # Also verify invalid route rejection is recorded when a candidate violates constraints
    from tools.route_validator import validate_route
    bad_route = Route(waypoints=[scene.start, scene.goal], strategy="naive_straight")
    vres = validate_route(bad_route, scene)
    assert not vres.is_valid
    assert "clearance" in (vres.rejection_reason or "").lower()


def test_e2e_simulated_permanent_tool_failure(tmp_path):
    scene = Scene.model_validate(json.loads((DATASETS / "case_a.json").read_text(encoding="utf-8")))

    def always_fail(args, real_fn):
        raise RuntimeError("Simulated permanent tool outage")

    agent = NavigationAgent(llm_client=StubLLMClient(), tool_hooks={"generate_routes": always_fail})
    res = agent.run(scene=scene, scene_dir=str(DATASETS), user_request="Find three routes.")
    assert res.status == "error"
    assert res.error is not None
    assert "3 retries" in res.error.message


def test_ollama_message_normalization():
    from agent.llm import OllamaLLMClient

    msgs = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "generate_routes", "arguments": '{"strategy": "visibility_graph"}'}}
            ],
        },
    ]
    norm = OllamaLLMClient._normalize_messages(msgs)
    assert isinstance(norm[1]["tool_calls"][0]["function"]["arguments"], dict)
    assert norm[1]["tool_calls"][0]["function"]["arguments"]["strategy"] == "visibility_graph"


def test_openai_client_retries_on_malformed_json(monkeypatch):
    from types import SimpleNamespace
    from agent.llm import OpenAILLMClient

    calls = {"n": 0}

    def fake_create(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            bad_tc = SimpleNamespace(id="1", function=SimpleNamespace(name="get_scene_information", arguments="{bad json"))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[bad_tc]))])
        good_tc = SimpleNamespace(id="1", function=SimpleNamespace(name="get_scene_information", arguments="{}"))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[good_tc]))])

    client = OpenAILLMClient(model="test-model", api_key="dummy-key")
    monkeypatch.setattr(client.client.chat.completions, "create", fake_create)
    resp = client.chat([{"role": "user", "content": "test"}], [])
    assert calls["n"] == 2
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "get_scene_information"


def test_agent_not_found_budget_exhausted_without_proof():
    # Connected scene where straight-line <= max_distance, but detour > max_distance
    scene = Scene(
        id="tight_dist",
        bounds={"min": [0, 0, 0], "max": [10, 10, 10]},
        start=[1, 5, 2],
        goal=[9, 5, 2],
        max_altitude=9.0,
        max_distance=8.5,
        clearance=0.5,
        obstacles=[{"id": "O1", "min": [4, 3, 0], "max": [6, 7, 5]}],
        preference="shortest",
    )
    agent = NavigationAgent(llm_client=StubLLMClient())
    res = agent.run(scene=scene, scene_dir=str(DATASETS), user_request="Find three routes and recommend the shortest.")
    assert res.status == "not_found"
    assert res.shortfall is not None
    assert res.shortfall.kind == "budget_exhausted"
    assert res.attempts == 12
    assert len(res.rejected_routes) > 0

