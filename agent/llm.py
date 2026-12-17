"""Configurable LLM provider clients: OpenAI-compatible, local Ollama, and offline Stub."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import httpx

from tools.route_generator import AVAILABLE_STRATEGIES


@dataclass
class ToolCall:
    """Normalized tool call returned by an LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    """Normalized response from an LLM provider."""

    content: Optional[str] = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient(Protocol):
    """Protocol for all LLM provider implementations."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Send conversation messages and tool definitions and return an LLMResponse."""
        ...


class OpenAILLMClient:
    """OpenAI-compatible API client with native tool calling and bounded retries."""

    MAX_API_RETRIES = 3

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
    ) -> None:
        from openai import OpenAI

        resolved_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError("LLM_API_KEY (or OPENAI_API_KEY) is required for OpenAI provider.")
        kwargs: dict[str, Any] = {"api_key": resolved_key, "timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        last_exc: Optional[Exception] = None
        for _ in range(self.MAX_API_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0.0,
                )
                if not response.choices:
                    raise ValueError("LLM provider returned empty choices.")
                msg = response.choices[0].message
                calls: list[ToolCall] = []
                if msg.tool_calls:
                    for tc in msg.tool_calls:
                        raw_args = tc.function.arguments
                        if isinstance(raw_args, dict):
                            args = raw_args
                        elif raw_args:
                            args = json.loads(raw_args)
                        else:
                            args = {}
                        calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
                return LLMResponse(content=msg.content, tool_calls=calls)
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"OpenAI-compatible LLM call failed after {self.MAX_API_RETRIES} attempts: {last_exc}") from last_exc


class OllamaLLMClient:
    """Local Ollama REST API client (/api/chat) with tool calling and bounded retries."""

    MAX_API_RETRIES = 3

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @staticmethod
    def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert OpenAI-style string tool arguments into dicts expected by Ollama /api/chat."""
        normalized: list[dict[str, Any]] = []
        for msg in messages:
            copy_msg = dict(msg)
            if copy_msg.get("role") == "assistant" and copy_msg.get("tool_calls"):
                norm_calls = []
                for tc in copy_msg["tool_calls"]:
                    fn = dict(tc.get("function", {}))
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            fn["arguments"] = json.loads(raw_args) if raw_args else {}
                        except json.JSONDecodeError:
                            fn["arguments"] = {}
                    norm_calls.append({"function": fn})
                copy_msg["tool_calls"] = norm_calls
            normalized.append(copy_msg)
        return normalized

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": self._normalize_messages(messages),
            "tools": tools,
            "stream": False,
            "options": {"temperature": 0.0},
        }
        last_exc: Optional[Exception] = None
        for _ in range(self.MAX_API_RETRIES):
            try:
                resp = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                msg = data.get("message", {})
                calls: list[ToolCall] = []
                for idx, tc in enumerate(msg.get("tool_calls", []) or []):
                    fn = tc.get("function", {})
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        raw_args = json.loads(raw_args) if raw_args else {}
                    calls.append(ToolCall(id=f"ollama_tc_{idx}", name=fn.get("name", ""), arguments=raw_args))
                return LLMResponse(content=msg.get("content"), tool_calls=calls)
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"Ollama LLM call failed after {self.MAX_API_RETRIES} attempts: {last_exc}") from last_exc


def _extract_constraint_updates(text: str) -> dict[str, Any]:
    """Extract constraint updates from natural-language instructions."""
    updates: dict[str, Any] = {}
    lower = text.lower()

    case_match = re.search(r"\bcase\s*([a-z0-9_]+)\b", lower)
    if case_match and ("obstacle" in lower or "use case" in lower or "scene" in lower):
        updates["obstacles_from_case"] = f"case_{case_match.group(1)}"

    alt_match = re.search(
        r"(?:limit\s+altitude\s+to|max(?:imum)?[\s_]+altitude(?:\s+to|\s+of)?|altitude\s*(?:cap|limit)?(?:\s+to|\s+of)?)\s*(\d+(?:\.\d+)?)\s*m?",
        lower,
    )
    if alt_match:
        updates["max_altitude"] = float(alt_match.group(1))

    dist_match = re.search(
        r"(?:limit\s+distance\s+to|max(?:imum)?[\s_]+distance(?:\s+to|\s+of)?)\s*(\d+(?:\.\d+)?)\s*m?",
        lower,
    )
    if dist_match:
        updates["max_distance"] = float(dist_match.group(1))

    clr_match = re.search(
        r"(?:minimum\s+clearance|clearance(?:\s+to|\s+of)?)\s*(\d+(?:\.\d+)?)\s*m?",
        lower,
    )
    if clr_match:
        updates["clearance"] = float(clr_match.group(1))

    if "greatest clearance" in lower or "maximum clearance" in lower or "max clearance" in lower or "safest" in lower:
        updates["preference"] = "greatest_clearance"
    elif "shortest" in lower:
        updates["preference"] = "shortest"

    return updates


class StubLLMClient:
    """Deterministic offline LLM stub for automated testing and offline execution.

    Follows the exact same multi-turn tool-calling protocol as a live LLM.
    """

    def __init__(self) -> None:
        self._call_counter = 0

    def _next_id(self) -> str:
        self._call_counter += 1
        return f"stub_tc_{self._call_counter}"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        user_msg = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        called_names = [m.get("name") for m in tool_msgs]

        # 1. Inspect scene
        if "get_scene_information" not in called_names:
            return LLMResponse(
                tool_calls=[ToolCall(id=self._next_id(), name="get_scene_information", arguments={})]
            )

        # 2. Extract and apply constraint updates if requested
        updates = _extract_constraint_updates(user_msg)
        if updates and "update_constraints" not in called_names:
            return LLMResponse(
                tool_calls=[ToolCall(id=self._next_id(), name="update_constraints", arguments=updates)]
            )

        # Parse latest tool results to track state
        valid_count = 0
        pending_validation = False
        feasibility_checked = "check_feasibility" in called_names
        is_proven_infeasible = False
        attempts_used = 0
        ranked_result: Optional[dict[str, Any]] = None

        for tm in tool_msgs:
            name = tm.get("name")
            try:
                payload = json.loads(tm.get("content", "{}"))
            except json.JSONDecodeError:
                payload = {}
            if name == "generate_routes":
                attempts_used += 1
                if payload.get("generated_count", 0) > 0:
                    pending_validation = True
            elif name == "validate_routes":
                pending_validation = False
                valid_count = payload.get("total_distinct_valid", valid_count)
            elif name == "check_feasibility":
                is_proven_infeasible = bool(payload.get("proven_infeasible", False))
            elif name == "rank_routes":
                ranked_result = payload

        # 3. If candidates were just generated, validate them
        if pending_validation:
            return LLMResponse(
                tool_calls=[ToolCall(id=self._next_id(), name="validate_routes", arguments={})]
            )

        # 4. Check feasibility if first generation yielded 0 valid routes
        if attempts_used >= 1 and valid_count == 0 and not feasibility_checked:
            return LLMResponse(
                tool_calls=[ToolCall(id=self._next_id(), name="check_feasibility", arguments={})]
            )

        # 5. Stop generating if we have 3 distinct valid routes, proven infeasible, or exhausted strategies/budget
        strategies_tried = [
            m.get("strategy")
            for m in (
                json.loads(tm.get("content", "{}"))
                for tm in tool_msgs
                if tm.get("name") == "generate_routes"
            )
        ]

        if not is_proven_infeasible and valid_count < 3 and attempts_used < 12:
            # Choose next strategy; cycle through available strategies
            strategy_order = list(AVAILABLE_STRATEGIES)
            if updates.get("preference") == "greatest_clearance" or "greatest clearance" in user_msg.lower():
                strategy_order = [
                    "wide_clearance",
                    "lateral_left",
                    "lateral_right",
                    "vertical_high",
                    "visibility_graph",
                    "diverse_astar",
                    "vertical_low",
                ]
            remaining = [s for s in strategy_order if s not in strategies_tried]
            next_strategy = remaining[0] if remaining else "diverse_astar"
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="generate_routes",
                        arguments={"strategy": next_strategy, "num_candidates": 3},
                    )
                ]
            )

        # 6. Compute metrics and rank if we have valid routes
        if valid_count > 0 and "calculate_route_metrics" not in called_names:
            return LLMResponse(
                tool_calls=[ToolCall(id=self._next_id(), name="calculate_route_metrics", arguments={})]
            )

        if valid_count > 0 and "rank_routes" not in called_names:
            return LLMResponse(
                tool_calls=[ToolCall(id=self._next_id(), name="rank_routes", arguments={})]
            )

        # 7. Final natural-language explanation grounded in deterministic tool outputs
        if is_proven_infeasible:
            feas_payload = next(
                (json.loads(tm["content"]) for tm in reversed(tool_msgs) if tm.get("name") == "check_feasibility"),
                {},
            )
            reason = feas_payload.get("reason", "No continuous valid path exists.")
            return LLMResponse(
                content=f"Navigation is infeasible: {reason}"
            )

        if valid_count == 0:
            return LLMResponse(
                content=f"No valid route was found within {attempts_used} planning attempts."
            )

        ranked_routes = (ranked_result or {}).get("ranked_routes", [])
        if ranked_routes:
            rec = ranked_routes[0]
            m = rec["metrics"]
            pref = ranked_result.get("preference", "shortest")
            return LLMResponse(
                content=(
                    f"Found {len(ranked_routes)} distinct valid route(s). "
                    f"Recommended route ({rec['route_id']}, strategy={rec['strategy']}, preference={pref}): "
                    f"length {m['length_m']:.3f} m, minimum clearance {m['min_clearance_m']:.3f} m, "
                    f"waypoints {m['waypoint_count']}, max altitude {m['max_altitude_m']:.3f} m."
                )
            )
        return LLMResponse(content="Planning completed.")


def build_llm_client(provider: Optional[str] = None) -> LLMClient:
    """Instantiate an LLMClient from environment configuration."""
    prov = (provider or os.getenv("LLM_PROVIDER") or "stub").strip().lower()
    model = os.getenv("LLM_MODEL", "")
    base_url = os.getenv("LLM_BASE_URL") or None
    api_key = os.getenv("LLM_API_KEY") or None

    if prov == "openai":
        return OpenAILLMClient(model=model or "gpt-4o-mini", api_key=api_key, base_url=base_url)
    if prov == "ollama":
        return OllamaLLMClient(model=model or "llama3.1", base_url=base_url or "http://localhost:11434")
    if prov == "stub":
        return StubLLMClient()
    raise ValueError(f"Unsupported LLM_PROVIDER '{prov}'. Expected 'openai', 'ollama', or 'stub'.")
