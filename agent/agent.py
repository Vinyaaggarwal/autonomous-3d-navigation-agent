"""LLM-orchestrated 3D navigation agent with deterministic tools, retries, and state."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

from agent.llm import LLMClient, ToolCall
from agent.prompts import SYSTEM_PROMPT, TOOL_DEFINITIONS
from agent.state import SessionState, init_or_load_session, save_session
from models.result_models import (
    ErrorInfo,
    PlanningResult,
    RejectedRoute,
    Shortfall,
    ValidatedRoute,
)
from models.schemas import Route, RouteMetrics, Scene, normalize_preference
from tools.route_generator import generate_routes, prove_infeasibility
from tools.route_metrics import calculate_route_metrics, routes_are_distinct
from tools.route_ranker import rank_routes
from tools.route_validator import validate_route
from utils.logging_utils import JsonlLogger


class NavigationAgent:
    """Coordinates LLM reasoning with deterministic 3D geometry, planning, and validation tools."""

    MAX_PLANNING_ATTEMPTS = 12
    MAX_TOOL_RETRIES = 3

    def __init__(
        self,
        llm_client: LLMClient,
        logger: Optional[JsonlLogger] = None,
        tool_hooks: Optional[dict[str, Callable[..., Any]]] = None,
    ) -> None:
        self.llm = llm_client
        self.logger = logger or JsonlLogger()
        # Optional hooks for testing simulated tool failures or custom overrides
        self.tool_hooks = tool_hooks or {}

    def run(
        self,
        scene: Scene,
        scene_dir: str,
        user_request: str,
        session_path: Optional[str | Path] = None,
    ) -> PlanningResult:
        """Execute a single natural-language navigation request."""
        self.logger.log(
            "incoming_request",
            {"scene_id": scene.id, "request": user_request, "session_path": str(session_path) if session_path else None},
        )

        state: SessionState = init_or_load_session(scene, scene_dir=scene_dir, session_path=session_path)
        state.previous_instructions.append(user_request)

        # Runtime state for this request
        pending_candidates: list[Route] = []
        valid_routes: list[tuple[Route, RouteMetrics]] = []
        rejected_routes: list[RejectedRoute] = []
        ranked_routes: list[ValidatedRoute] = []
        seen_route_sigs: set[tuple[tuple[float, float, float], ...]] = set()
        attempts = 0
        proven_infeasible = False
        infeasibility_reason = ""

        def route_signature(r: Route) -> tuple[tuple[float, float, float], ...]:
            return tuple((round(w.x, 4), round(w.y, 4), round(w.z, 4)) for w in r.waypoints)

        def current_scene() -> Scene:
            return state.constraints.to_scene()

        def exec_get_scene_information(_: dict[str, Any]) -> dict[str, Any]:
            sc = current_scene()
            return {
                "scene_id": sc.id,
                "bounds": {"min": sc.bounds.min.to_list(), "max": sc.bounds.max.to_list()},
                "start": sc.start.to_list(),
                "goal": sc.goal.to_list(),
                "max_altitude": sc.max_altitude,
                "max_distance": sc.max_distance,
                "clearance": sc.clearance,
                "obstacles": [
                    {"id": o.id, "min": o.min.to_list(), "max": o.max.to_list()}
                    for o in sc.obstacles
                ],
                "preference": sc.preference,
            }

        def exec_update_constraints(args: dict[str, Any]) -> dict[str, Any]:
            if "obstacles_from_case" in args and args["obstacles_from_case"]:
                case_name = str(args["obstacles_from_case"]).strip().lower()
                if not case_name.endswith(".json"):
                    case_name = f"{case_name}.json"
                case_path = Path(state.constraints.scene_dir or scene_dir) / case_name
                if not case_path.exists():
                    raise FileNotFoundError(f"Referenced case file not found: {case_path}")
                ref_scene = Scene.model_validate(json.loads(case_path.read_text(encoding="utf-8")))
                state.constraints.obstacles = ref_scene.obstacles
                state.constraints.scene_id = ref_scene.id

            if args.get("max_altitude") is not None:
                state.constraints.max_altitude = float(args["max_altitude"])
            if args.get("max_distance") is not None:
                state.constraints.max_distance = float(args["max_distance"])
            if args.get("clearance") is not None:
                state.constraints.clearance = float(args["clearance"])
            if args.get("preference") is not None:
                state.constraints.preference = normalize_preference(str(args["preference"]))

            # Validate updated constraints as a Scene
            updated = current_scene()
            self.logger.log("parsed_constraints", updated.model_dump(mode="json"))
            return {"status": "updated", "constraints": exec_get_scene_information({})}

        def exec_generate_routes(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal attempts
            if attempts >= self.MAX_PLANNING_ATTEMPTS:
                return {
                    "strategy": args.get("strategy", "visibility_graph"),
                    "generated_count": 0,
                    "budget_exhausted": True,
                    "attempts": attempts,
                }
            attempts += 1
            strategy = str(args.get("strategy", "visibility_graph"))
            num_candidates = int(args.get("num_candidates", 3))
            sc = current_scene()
            existing = [r for r, _ in valid_routes]
            candidates = generate_routes(sc, strategy=strategy, existing_routes=existing, num_candidates=num_candidates)

            added = 0
            for cand in candidates:
                sig = route_signature(cand)
                if sig not in seen_route_sigs:
                    seen_route_sigs.add(sig)
                    pending_candidates.append(cand)
                    added += 1

            self.logger.log(
                "route_generation",
                {"attempt": attempts, "strategy": strategy, "generated": len(candidates), "new_candidates": added},
            )
            return {
                "strategy": strategy,
                "generated_count": added,
                "pending_to_validate": len(pending_candidates),
                "attempts": attempts,
            }

        def exec_validate_routes(_: dict[str, Any]) -> dict[str, Any]:
            nonlocal pending_candidates
            sc = current_scene()
            accepted_now = 0
            rejected_now = 0
            outcomes: list[dict[str, Any]] = []

            for cand in pending_candidates:
                vres = validate_route(cand, sc)
                if not vres.is_valid:
                    rejected_now += 1
                    rej = RejectedRoute(
                        waypoints=cand.to_point_lists(),
                        strategy=cand.strategy,
                        rejection_reason=vres.rejection_reason or "Validation failed",
                        length_m=vres.length_m,
                        min_clearance_m=vres.min_clearance_m,
                        validation_details=vres.validation_details,
                    )
                    rejected_routes.append(rej)
                    self.logger.log("rejected_candidate", rej.model_dump(mode="json"))
                    outcomes.append({"strategy": cand.strategy, "is_valid": False, "reason": rej.rejection_reason})
                    continue

                # Check distinctness against already accepted routes
                is_distinct = True
                min_sep = float("inf")
                for existing_r, _ in valid_routes:
                    ok, sep = routes_are_distinct(cand, existing_r)
                    if sep < min_sep:
                        min_sep = sep
                    if not ok:
                        is_distinct = False
                        break

                if not is_distinct:
                    rejected_now += 1
                    reason = f"Not sufficiently distinct from existing valid route (min separation {min_sep:.3f} m < 1.500 m)."
                    rej = RejectedRoute(
                        waypoints=cand.to_point_lists(),
                        strategy=cand.strategy,
                        rejection_reason=reason,
                        length_m=vres.length_m,
                        min_clearance_m=vres.min_clearance_m,
                        validation_details=vres.validation_details,
                    )
                    rejected_routes.append(rej)
                    self.logger.log("rejected_candidate", rej.model_dump(mode="json"))
                    outcomes.append({"strategy": cand.strategy, "is_valid": False, "reason": reason})
                    continue

                if len(valid_routes) < 3:
                    metrics = calculate_route_metrics(cand, sc)
                    valid_routes.append((cand, metrics))
                    accepted_now += 1
                    self.logger.log(
                        "validation_outcome",
                        {"strategy": cand.strategy, "is_valid": True, "metrics": metrics.model_dump(mode="json")},
                    )
                    outcomes.append({"strategy": cand.strategy, "is_valid": True, "metrics": metrics.model_dump(mode="json")})

            pending_candidates = []
            return {
                "accepted_now": accepted_now,
                "rejected_now": rejected_now,
                "total_distinct_valid": len(valid_routes),
                "outcomes": outcomes,
            }

        def exec_check_feasibility(_: dict[str, Any]) -> dict[str, Any]:
            nonlocal proven_infeasible, infeasibility_reason
            sc = current_scene()
            proven_infeasible, infeasibility_reason = prove_infeasibility(sc)
            return {"proven_infeasible": proven_infeasible, "reason": infeasibility_reason}

        def exec_calculate_route_metrics(_: dict[str, Any]) -> dict[str, Any]:
            sc = current_scene()
            results = []
            for idx, (r, _) in enumerate(valid_routes, start=1):
                m = calculate_route_metrics(r, sc)
                results.append({"index": idx, "strategy": r.strategy, "metrics": m.model_dump(mode="json")})
            return {"routes": results}

        def exec_rank_routes(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal ranked_routes
            pref = state.constraints.preference
            if args.get("preference"):
                pref = normalize_preference(str(args["preference"]))
                state.constraints.preference = pref
            ranked_routes = rank_routes(valid_routes, pref)
            self.logger.log(
                "ranking_decision",
                {"preference": pref, "ranked_count": len(ranked_routes)},
            )
            return {
                "preference": pref,
                "ranked_routes": [r.model_dump(mode="json") for r in ranked_routes],
            }

        tool_registry: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "get_scene_information": exec_get_scene_information,
            "update_constraints": exec_update_constraints,
            "generate_routes": exec_generate_routes,
            "validate_routes": exec_validate_routes,
            "check_feasibility": exec_check_feasibility,
            "calculate_route_metrics": exec_calculate_route_metrics,
            "rank_routes": exec_rank_routes,
        }

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_request},
        ]

        explanation = ""
        max_turns = 35
        try:
            for _ in range(max_turns):
                resp = self.llm.chat(messages, TOOL_DEFINITIONS)
                self.logger.log(
                    "llm_decision",
                    {
                        "has_content": bool(resp.content),
                        "tool_calls": [{"name": tc.name, "arguments": tc.arguments} for tc in resp.tool_calls],
                    },
                )

                if not resp.tool_calls:
                    explanation = resp.content or ""
                    break

                assistant_tool_calls = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in resp.tool_calls
                ]
                messages.append({"role": "assistant", "content": resp.content or "", "tool_calls": assistant_tool_calls})

                for tc in resp.tool_calls:
                    result_payload = self._invoke_tool_with_retries(tc, tool_registry)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": json.dumps(result_payload),
                        }
                    )
        except Exception as exc:
            self.logger.log("error", {"stage": "agent_loop", "error": str(exc)})
            return PlanningResult(
                status="error",
                scene_id=state.constraints.scene_id,
                preference=state.constraints.preference,
                attempts=attempts,
                rejected_routes=rejected_routes,
                explanation=f"Agent execution failed: {exc}",
                error=ErrorInfo(code="AGENT_EXECUTION_ERROR", message=str(exc)),
                constraints=exec_get_scene_information({}),
            )

        # Ensure metrics and ranking are computed if LLM stopped early with valid routes
        if valid_routes and not ranked_routes:
            ranked_routes = rank_routes(valid_routes, state.constraints.preference)

        # Determine final status strictly from deterministic state
        shortfall: Optional[Shortfall] = None
        if len(ranked_routes) >= 3:
            status = "ok"
            ranked_routes = ranked_routes[:3]
        elif 1 <= len(ranked_routes) <= 2:
            status = "partial"
            if proven_infeasible:
                shortfall = Shortfall(kind="proven", reason=infeasibility_reason)
            else:
                shortfall = Shortfall(
                    kind="budget_exhausted",
                    reason=f"Found {len(ranked_routes)} distinct valid route(s) within {attempts} attempt(s); fewer than 3 distinct feasible routes discovered.",
                )
        else:
            if not proven_infeasible:
                proven_infeasible, infeasibility_reason = prove_infeasibility(current_scene())
            if proven_infeasible:
                status = "infeasible"
                shortfall = Shortfall(kind="proven", reason=infeasibility_reason)
            else:
                status = "not_found"
                shortfall = Shortfall(
                    kind="budget_exhausted",
                    reason=f"No valid route found within {attempts} attempt(s), and infeasibility could not be mathematically proven.",
                )

        recommended = ranked_routes[0] if ranked_routes else None
        if not explanation:
            if recommended:
                m = recommended.metrics
                explanation = (
                    f"Recommended {recommended.route_id} ({recommended.strategy}): "
                    f"length {m.length_m:.3f} m, min clearance {m.min_clearance_m:.3f} m."
                )
            elif shortfall:
                explanation = shortfall.reason

        final_result = PlanningResult(
            status=status,
            scene_id=state.constraints.scene_id,
            preference=state.constraints.preference,
            routes=ranked_routes,
            recommended_route=recommended,
            rejected_routes=rejected_routes,
            attempts=attempts,
            explanation=explanation,
            shortfall=shortfall,
            constraints=exec_get_scene_information({}),
        )

        self.logger.log(
            "final_recommendation",
            {
                "status": final_result.status,
                "attempts": final_result.attempts,
                "route_count": len(final_result.routes),
                "recommended_route_id": recommended.route_id if recommended else None,
            },
        )

        # Persist session state
        state.last_status = final_result.status
        state.attempted_routes.extend([r.model_dump(mode="json") for r in ranked_routes])
        state.validation_results.extend([r.model_dump(mode="json") for r in rejected_routes])
        if session_path is not None:
            save_session(state, session_path)

        return final_result

    def _invoke_tool_with_retries(
        self,
        tc: ToolCall,
        registry: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
    ) -> dict[str, Any]:
        """Invoke a deterministic tool with up to MAX_TOOL_RETRIES retries on failure."""
        if tc.name not in registry:
            raise ValueError(f"Unknown tool requested by LLM: {tc.name}")

        last_exc: Optional[Exception] = None
        for attempt_idx in range(1, self.MAX_TOOL_RETRIES + 1):
            try:
                self.logger.log("tool_invocation", {"tool": tc.name, "arguments": tc.arguments, "try": attempt_idx})
                if tc.name in self.tool_hooks:
                    return self.tool_hooks[tc.name](tc.arguments, registry[tc.name])
                return registry[tc.name](tc.arguments)
            except Exception as exc:
                last_exc = exc
                self.logger.log(
                    "retry_attempt",
                    {"tool": tc.name, "try": attempt_idx, "max_retries": self.MAX_TOOL_RETRIES, "error": str(exc)},
                )
        raise RuntimeError(f"Tool '{tc.name}' failed after {self.MAX_TOOL_RETRIES} retries: {last_exc}") from last_exc
