"""CLI entry point for the Autonomous 3D Navigation AI Agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import ValidationError

from agent.agent import NavigationAgent
from agent.llm import build_llm_client
from models.result_models import ErrorInfo, PlanningResult
from models.schemas import Scene
from utils.logging_utils import JsonlLogger


def _write_result(result: PlanningResult, out_path: Path) -> None:
    """Write PlanningResult to disk as formatted JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")


def execute_request(
    scene_path: str | Path,
    request_text: str,
    out_path: str | Path,
    session_path: Optional[str | Path] = None,
    log_path: Optional[str | Path] = None,
    provider: Optional[str] = None,
) -> PlanningResult:
    """Execute a navigation planning request and write the result JSON."""
    load_dotenv()
    logger = JsonlLogger(log_path=log_path)
    sc_path = Path(scene_path)
    out = Path(out_path)

    try:
        if not sc_path.exists():
            raise FileNotFoundError(f"Scene file not found: {sc_path}")
        raw_scene = json.loads(sc_path.read_text(encoding="utf-8"))
        scene = Scene.model_validate(raw_scene)
    except (FileNotFoundError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        logger.log("error", {"stage": "load_scene", "scene_path": str(sc_path), "error": str(exc)})
        err_result = PlanningResult(
            status="error",
            explanation=f"Invalid scene input: {exc}",
            error=ErrorInfo(code="INVALID_SCENE_INPUT", message=str(exc)),
        )
        _write_result(err_result, out)
        return err_result

    try:
        llm_client = build_llm_client(provider=provider)
        agent = NavigationAgent(llm_client=llm_client, logger=logger)
        result = agent.run(
            scene=scene,
            scene_dir=str(sc_path.parent),
            user_request=request_text,
            session_path=session_path,
        )
    except Exception as exc:
        logger.log("error", {"stage": "agent_init_or_run", "error": str(exc)})
        result = PlanningResult(
            status="error",
            scene_id=scene.id,
            preference=scene.preference,
            explanation=f"Agent failure: {exc}",
            error=ErrorInfo(code="AGENT_ERROR", message=str(exc)),
        )

    _write_result(result, out)
    return result


def main(argv: Optional[list[str]] = None) -> int:
    """CLI main function. Exits 0 whenever a result file is written."""
    parser = argparse.ArgumentParser(
        description="Autonomous 3D Navigation AI Agent",
    )
    parser.add_argument("--scene", required=True, help="Path to scene JSON file.")
    parser.add_argument("--request", required=True, help="Natural-language navigation request.")
    parser.add_argument("--out", required=True, help="Output result JSON file path.")
    parser.add_argument("--session", default=None, help="Optional session state JSON file path.")
    parser.add_argument("--log", default="logs/agent_execution.jsonl", help="Structured JSONL log path.")
    parser.add_argument("--provider", default=None, help="Optional LLM provider override (openai|ollama|stub).")
    args = parser.parse_args(argv)

    try:
        execute_request(
            scene_path=args.scene,
            request_text=args.request,
            out_path=args.out,
            session_path=args.session,
            log_path=args.log,
            provider=args.provider,
        )
        return 0
    except OSError as exc:
        print(f"Failed to write output file: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Unexpected CLI failure: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
