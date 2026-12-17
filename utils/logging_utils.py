"""Structured JSON Lines (JSONL) logging with credential scrubbing."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


_SENSITIVE_KEYS = {"api_key", "apikey", "authorization", "token", "secret", "password", "llm_api_key"}


def _scrub(obj: Any) -> Any:
    """Recursively redact sensitive keys from logged payloads."""
    if isinstance(obj, dict):
        return {
            k: ("[REDACTED]" if str(k).lower() in _SENSITIVE_KEYS else _scrub(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_scrub(item) for item in obj]
    return obj


class JsonlLogger:
    """Append-only structured JSONL logger."""

    def __init__(self, log_path: Optional[str | Path] = None) -> None:
        if log_path is None:
            log_path = Path("logs") / "agent_execution.jsonl"
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, data: Optional[dict[str, Any]] = None) -> None:
        """Write a single structured JSON line."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "data": _scrub(data or {}),
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
