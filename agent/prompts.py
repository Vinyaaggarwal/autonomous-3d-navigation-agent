"""System prompts and tool JSON schemas for the 3D navigation LLM agent."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """You are an Autonomous 3D Drone Navigation Planning Agent.
Your job is to interpret the user's natural-language navigation request, maintain and update scene constraints,
orchestrate deterministic planning, validation, metrics, and ranking tools, and explain the final recommendation
using ONLY exact metrics returned by the deterministic tools.

CRITICAL RULES:
1. Never perform geometric or distance calculations yourself. Always use the provided tools.
2. Always call `get_scene_information` first to inspect current constraints.
3. If the user's instruction changes any constraint (e.g., obstacles from another case like Case B, max_altitude,
   max_distance, clearance, or preference), call `update_constraints` while preserving all unchanged constraints.
4. Generate candidate routes using `generate_routes` with diverse strategies (visibility_graph, lateral_left,
   lateral_right, vertical_high, vertical_low, wide_clearance, diverse_astar).
5. Always validate every generated candidate using `validate_routes`. Never accept an unvalidated route.
6. If candidates are invalid or fewer than 3 distinct valid routes are found, request alternative strategies
   within the 12-attempt budget.
7. Call `check_feasibility` when routes fail to determine if infeasibility is mathematically proven.
8. Once planning is complete, call `calculate_route_metrics` and `rank_routes` on the valid distinct routes.
9. In your final response, explain the recommended route and alternatives using the exact 3-decimal-place
   metrics returned by `rank_routes`.
"""

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_scene_information",
            "description": "Retrieve the current active scene constraints, bounds, start, goal, obstacles, and preference.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_constraints",
            "description": "Update one or more planning constraints while preserving all other existing constraints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "obstacles_from_case": {
                        "type": "string",
                        "description": "Optional case name (e.g., 'case_a', 'case_b', 'case_c') to load obstacles from.",
                    },
                    "max_altitude": {"type": "number", "description": "New maximum altitude in metres."},
                    "max_distance": {"type": "number", "description": "New maximum route distance in metres."},
                    "clearance": {"type": "number", "description": "New minimum obstacle clearance in metres."},
                    "preference": {
                        "type": "string",
                        "enum": ["shortest", "greatest_clearance"],
                        "description": "Ranking preference.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_routes",
            "description": "Generate candidate 3D routes using a deterministic planning strategy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy": {
                        "type": "string",
                        "enum": [
                            "visibility_graph",
                            "lateral_left",
                            "lateral_right",
                            "vertical_high",
                            "vertical_low",
                            "wide_clearance",
                            "diverse_astar",
                        ],
                        "description": "Route generation strategy.",
                    },
                    "num_candidates": {
                        "type": "integer",
                        "description": "Maximum number of candidate routes to generate.",
                        "default": 3,
                    },
                },
                "required": ["strategy"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_routes",
            "description": "Deterministically validate candidate routes against bounds, altitude, clearance, distance, and distinctness.",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "IDs of generated candidates to validate (omit to validate all pending candidates).",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_feasibility",
            "description": "Run mathematical infeasibility proof check on the current scene constraints.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_route_metrics",
            "description": "Compute deterministic length, minimum clearance, waypoint count, and max altitude for valid routes.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rank_routes",
            "description": "Rank all validated distinct routes according to the active preference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "preference": {
                        "type": "string",
                        "enum": ["shortest", "greatest_clearance"],
                        "description": "Optional preference override; defaults to active constraint preference.",
                    }
                },
                "required": [],
            },
        },
    },
]
