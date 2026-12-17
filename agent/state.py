"""Persistent session state management for multi-turn agent requests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from models.schemas import AgentConstraints, Scene


class SessionState(BaseModel):
    """Persisted agent state across CLI invocations."""

    constraints: AgentConstraints
    previous_instructions: list[str] = Field(default_factory=list)
    attempted_routes: list[dict[str, Any]] = Field(default_factory=list)
    validation_results: list[dict[str, Any]] = Field(default_factory=list)
    last_status: Optional[str] = None


def load_session(session_path: str | Path) -> Optional[SessionState]:
    """Load SessionState from disk if the file exists."""
    path = Path(session_path)
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return SessionState.model_validate(raw)


def save_session(state: SessionState, session_path: str | Path) -> None:
    """Persist SessionState to disk as formatted JSON."""
    path = Path(session_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(state.model_dump_json(indent=2), encoding="utf-8")


def init_or_load_session(
    scene: Scene,
    scene_dir: str,
    session_path: Optional[str | Path],
) -> SessionState:
    """Load an existing session if present, or initialize a new one from `scene`."""
    if session_path is not None:
        existing = load_session(session_path)
        if existing is not None:
            existing.constraints.scene_dir = scene_dir
            return existing
    return SessionState(constraints=AgentConstraints.from_scene(scene, scene_dir=scene_dir))
