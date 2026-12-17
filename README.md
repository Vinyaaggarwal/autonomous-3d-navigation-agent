# Autonomous 3D Navigation AI Agent

A production-quality, modular Python backend and LLM-orchestrated AI agent for autonomous 3D drone path planning in bounded environments with axis-aligned rectangular obstacles.

---

## 1. Project Overview

The Autonomous 3D Navigation AI Agent translates natural-language navigation instructions into structured 3D planning constraints, orchestrates deterministic path-planning, continuous geometric validation, metric calculation, and ranking tools via an LLM tool-calling loop, and returns up to three distinct, mathematically validated routes along with a metric-grounded recommendation.

Key capabilities:
- **Natural-language understanding & persistent session state** (`--session`) that retains unchanged constraints across multi-turn follow-up requests.
- **Exact continuous 3D geometry** using analytical piecewise-quadratic segment-to-AABB distance calculations (no sparse waypoint approximations).
- **Multi-strategy deterministic route generation** (3D visibility graph + Dijkstra, directional lateral/vertical detours, clearance-weighted 3D grid A*, and repulsion-based diverse planning).
- **Strict independent validation & bidirectional 0.02 m distinctness checks** (>= 1.5 m separation).
- **Mathematical infeasibility proof** via exact cell-decomposition connectivity analysis.
- **Configurable LLM providers**: OpenAI-compatible APIs, local Ollama, and an offline `StubLLMClient` for automated testing.

### Design Guarantees & Verification Evidence

- **Deterministic Geometry & Validation**: All distance, clearance, bounds, altitude, distinctness (`0.02` m bidirectional sampling), and infeasibility proof calculations are performed in deterministic Python/NumPy (`tools/`), never by the LLM.
- **Genuine Tool-Calling Orchestration**: The LLM (`agent/llm.py`, `agent/agent.py`) interprets natural-language instructions, decides which tools to invoke (`get_scene_information`, `update_constraints`, `generate_routes`, `validate_routes`, `check_feasibility`, `calculate_route_metrics`, `rank_routes`), and chooses alternative strategies based on tool outputs.
- **Rejection & Bounded Replanning**: Invalid or non-distinct candidates are rejected by `tools/route_validator.py` and `tools/route_metrics.py`, recorded in `rejected_routes`, and replanned within a strict 12-attempt planning budget (and max 3 retries per tool call).
- **Code-Computed Metrics & Ranking**: Route length, minimum clearance, waypoint count, and preference-based ranking (`shortest` / `greatest_clearance` with `0.001` m tie-breaking) are computed deterministically by `tools/route_metrics.py` and `tools/route_ranker.py`.
- **Execution Traces**: Every run writes structured JSONL events (`incoming_request`, `llm_decision`, `tool_invocation`, `route_generation`, `validation_outcome`, `rejected_candidate`, `retry_attempt`, `ranking_decision`, `final_recommendation`) to `logs/sample_execution.jsonl`.

---

## 2. Architecture Diagram

```mermaid
flowchart TD
    CLI["run.py (CLI Entry Point)"] --> Agent["agent/agent.py (NavigationAgent)"]
    CLI --> State["agent/state.py (SessionState)"]
    Agent --> LLM["agent/llm.py (OpenAI / Ollama / Stub)"]
    Agent --> Prompts["agent/prompts.py (System Prompt & Tool Schemas)"]
    Agent --> Logger["utils/logging_utils.py (JSONL Logger)"]

    Agent -->|Tool Calls| Gen["tools/route_generator.py"]
    Agent -->|Tool Calls| Val["tools/route_validator.py"]
    Agent -->|Tool Calls| Met["tools/route_metrics.py"]
    Agent -->|Tool Calls| Rank["tools/route_ranker.py"]

    Gen --> Geom["tools/geometry.py (Continuous 3D Geometry)"]
    Val --> Geom
    Met --> Geom

    Agent --> Models["models/schemas.py & models/result_models.py"]
    CLI --> Out["results/*.json (Validated against schema/result.schema.json)"]
```

---

## 3. Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `run.py` | CLI entry point, `.env` loading, input validation, error-safe JSON output writing, exit code handling. |
| `agent/agent.py` | Core tool-calling orchestration loop, bounded retries (max 12 planning attempts, max 3 tool retries), status determination, session updates. |
| `agent/llm.py` | Provider abstraction (`OpenAILLMClient`, `OllamaLLMClient`, `StubLLMClient`) and `build_llm_client()` factory. |
| `agent/prompts.py` | System prompt and JSON tool schemas (`get_scene_information`, `update_constraints`, `generate_routes`, `validate_routes`, `check_feasibility`, `calculate_route_metrics`, `rank_routes`). |
| `agent/state.py` | `SessionState` persistence (`load_session`, `save_session`, `init_or_load_session`). |
| `tools/geometry.py` | Exact Euclidean distance, point-to-box distance, continuous analytical segment-to-box distance, bounds checks, and 0.02 m route sampling. |
| `tools/route_generator.py` | Multi-strategy 3D route generation (`visibility_graph`, `lateral_left`, `lateral_right`, `vertical_high`, `vertical_low`, `wide_clearance`, `diverse_astar`) and `prove_infeasibility()`. |
| `tools/route_validator.py` | Independent 7-point deterministic route validator (`1e-6` m tolerance, max 30 waypoints). |
| `tools/route_metrics.py` | Route length, minimum clearance, and bidirectional 0.02 m distinctness (`>= 1.5` m) calculation. |
| `tools/route_ranker.py` | Deterministic sorting for `shortest` and `greatest_clearance` with `0.001` m tie-breaking. |
| `models/schemas.py` | Pydantic models for `Point3D`, `Obstacle`, `Bounds`, `Scene`, `Route`, `RouteMetrics`, `AgentConstraints`, `PlanningRequest`. |
| `models/result_models.py` | Pydantic models for `PlanningResult`, `ValidatedRoute`, `RejectedRoute`, `Shortfall`, `ErrorInfo`. |
| `utils/logging_utils.py` | Structured JSONL logger with automatic redaction of sensitive keys. |

---

## 4. Agent Workflow

1. **Inspect Scene**: The agent calls `get_scene_information` to inspect active bounds, start, goal, altitude/distance/clearance limits, obstacles, and preference.
2. **Update Constraints**: If the natural-language request modifies constraints (e.g., *"Use case B obstacles and limit altitude to 4 m"*), the agent calls `update_constraints`, preserving all unspecified constraints from the active session.
3. **Iterative Planning & Validation** (up to 12 attempts):
   - Calls `generate_routes` with a chosen strategy.
   - Calls `validate_routes` to verify all 7 geometric/operational rules and bidirectional `>= 1.5` m distinctness against previously accepted routes.
   - Records any rejected candidates with detailed reasons in `rejected_routes`.
   - If fewer than 3 distinct valid routes are found, selects an alternative strategy or calls `check_feasibility`.
4. **Metrics & Ranking**: Calls `calculate_route_metrics` and `rank_routes` on the validated distinct routes.
5. **Explanation**: Summarizes the recommended route and alternatives using the exact 3-decimal-place metrics returned by the deterministic tools.

---

## 5. Geometry and Validation Approach

- **Continuous Segment-to-Box Distance**: `segment_to_box_distance(p1, p2, box_min, box_max)` partitions $t \in [0, 1]$ at all axis-plane crossings of $P(t) = p_1 + t(p_2 - p_1)$ into at most 7 sub-intervals. On each sub-interval, squared distance to the AABB is a smooth quadratic $a t^2 + b t + c$ minimized analytically at endpoints or $-b / (2a)$.
- **Numerical Tolerance**: `1e-6` m (`TOLERANCE = 1e-6`), so touching the exact required clearance is valid.
- **Validation Rules** (`tools/route_validator.py`):
  1. First waypoint equals `start` (within `1e-6` m).
  2. Last waypoint equals `goal` (within `1e-6` m).
  3. Waypoint count in `[2, 30]`.
  4. Every segment stays inside `bounds`.
  5. Every segment stays at or below `max_altitude`.
  6. Every segment maintains `>= clearance - 1e-6` from every obstacle.
  7. Total route length `<= max_distance + 1e-6`.
- **Distinctness** (`tools/route_metrics.py`): Samples both routes at `0.02` m intervals and checks bidirectional Hausdorff separation `>= 1.5 - 1e-6` m.

---

## 6. Route-Generation Algorithm

- **3D Visibility Graph + Dijkstra**: Constructs candidate nodes around obstacle corners expanded by `clearance + margin`, corridor midpoints between adjacent obstacles, and (for `wide_clearance`) boundary-hugging points. Connects collision-free segments and runs Dijkstra with strategy-specific cost functions (`visibility_graph`, `lateral_left`, `lateral_right`, `vertical_high`, `vertical_low`, `wide_clearance`, `diverse_astar`), followed by greedy line-of-sight path simplification.
- **3D Grid A\***: Adaptive 26-connected 3D grid search used for clearance-maximizing and repulsion-based diverse pathfinding when visibility graphs need additional spatial diversity.
- **Mathematical Infeasibility Proof** (`prove_infeasibility`): Partitions the operating volume along obstacle, clearance, and start/goal planes; marks a cell provably blocked only when all 8 corners are strictly within `clearance - 1e-6` of a single obstacle; and runs 26-connected BFS to prove disconnection between `start` and `goal`.

---

## 7. LLM Provider Configuration

Configure any OpenAI-compatible endpoint, local Ollama, or the offline stub via `.env` or environment variables (**no code changes required**). Users must obtain their own API credentials from their chosen provider; never commit `.env` or real keys.

Core environment variables:
- `LLM_PROVIDER`: `openai` (any OpenAI-compatible API), `ollama` (local Ollama), or `stub` (offline deterministic test stub).
- `LLM_BASE_URL`: Provider base URL (required for non-OpenAI endpoints and Ollama).
- `LLM_API_KEY`: Provider API key (not needed for `ollama` or `stub`).
- `LLM_MODEL`: Model identifier supported by the selected provider.

### Free Provider Configuration Examples

**1. Google AI Studio**
```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.5-flash-lite
LLM_API_KEY=your-google-ai-studio-key
```

**2. Groq**
```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=llama-3.3-70b-versatile
LLM_API_KEY=your-groq-api-key
```

**3. Cerebras**
```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.cerebras.ai/v1
LLM_MODEL=llama-3.3-70b
LLM_API_KEY=your-cerebras-api-key
```

**4. Mistral**
```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://api.mistral.ai/v1
LLM_MODEL=mistral-small-latest
LLM_API_KEY=your-mistral-api-key
```

**5. OpenRouter (Free Tier)**
```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=meta-llama/llama-3.3-70b-instruct:free
LLM_API_KEY=your-openrouter-api-key
```

**6. GitHub Models**
```env
LLM_PROVIDER=openai
LLM_BASE_URL=https://models.inference.ai.azure.com
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=your-github-pat
```

**7. Local Ollama (No API key required)**
```env
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434
LLM_MODEL=llama3.1
```

**8. Offline Deterministic Stub (Automated Tests)**
```env
LLM_PROVIDER=stub
```

---

## 8. Installation Instructions

```bash
git clone <repository-url>
cd autonomous-3d-navigation-agent
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

---

## 9. Environment Configuration

Copy `.env.example` to `.env` and fill in your provider settings:

```bash
cp .env.example .env
```

`.env` and `*.key` files are excluded in `.gitignore`.

---

## 10. Run Commands

```bash
# Case A
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session session.json

# Case B (reusing session from Case A)
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session session.json

# Case B (greatest clearance, reusing same session)
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session session.json

# Case C (infeasible wall)
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

---

## 11. Test Commands

Run the complete offline automated test suite (geometry, validation, generation, ranking, agent orchestration, session persistence, malformed input, and simulated tool failures):

```bash
pytest -v tests
```

---

## 12. Public Case Descriptions

Common settings: Bounds `(0,0,0)` to `(10,10,10)`, Start `(1,5,2)`, Goal `(9,5,2)`, Max distance `30 m`, Clearance `0.5 m`, Initial preference `shortest`.

- **Case A** (`datasets/case_a.json`): Altitude cap `9 m`, Obstacle `O1` `(4,3,0)-(6,7,5)`. Expected: `ok` with 3 distinct feasible routes.
- **Case B** (`datasets/case_b.json`): Altitude cap `4 m`, Obstacles `O1` `(4,3,0)-(6,7,5)` and `O2` `(4,0,0)-(6,2,9)`. Expected: replanning around `O1` and `O2` under `4 m` altitude cap while preserving session constraints, then re-ranking for `greatest_clearance`.
- **Case C** (`datasets/case_c.json`): Altitude cap `9 m`, Obstacle `wall` `(4,0,0)-(6,10,10)`. Expected: `infeasible` with `shortfall.kind = "proven"`.

---

## 13. Output JSON Explanation

Every execution writes a JSON file conforming to `schema/result.schema.json`:
- `status`: `ok` (3 distinct valid routes), `partial` (1–2 routes), `infeasible` (proven infeasible), `not_found` (budget exhausted without proof), or `error`.
- `routes`: Up to 3 ranked `ValidatedRoute` objects with `rank`, `route_id`, `strategy`, `waypoints`, and `metrics` (`length_m`, `min_clearance_m`, `waypoint_count`, `max_altitude_m` to 3 decimal places).
- `recommended_route`: First-ranked route (`rank == 1`).
- `rejected_routes`: Invalid or non-distinct candidates with rejection reasons.
- `attempts`: Number of planning attempts executed (`<= 12`).
- `shortfall`: Present when `< 3` routes are returned (`kind`: `proven` or `budget_exhausted`).
- `explanation`: Natural-language summary grounded in computed metrics.

---

## 14. Logging Explanation

Structured JSON Lines (`.jsonl`) logs are written to `logs/agent_execution.jsonl` (or `--log <path>`). Logged events include `incoming_request`, `parsed_constraints`, `llm_decision`, `tool_invocation`, `route_generation`, `validation_outcome`, `rejected_candidate`, `retry_attempt`, `ranking_decision`, `final_recommendation`, and `error`. Sensitive keys such as `api_key` are automatically redacted. A sample log is included at `logs/sample_execution.jsonl`.

---

## 15. Assumptions and Known Limitations

- **Axis-Aligned Obstacles**: Obstacles are modeled strictly as 3D axis-aligned bounding boxes (AABBs).
- **Piecewise-Linear Flight**: Routes are 3D polylines; turning radius and vehicle dynamics are not modeled.
- **Distance-Only Infeasibility**: While geometric disconnection is mathematically proven via cell decomposition, scenes that are connected in free space but exceed `max_distance` only via detour geometry (while straight-line `dist(start, goal) <= max_distance`) report `not_found` (`budget_exhausted`) rather than claiming unproven infeasibility.
- **Stubbed Offline Mode**: `LLM_PROVIDER=stub` uses deterministic rule-based tool orchestration for offline testing; live `openai` or `ollama` providers require a valid endpoint/model.
