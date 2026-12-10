"""Append-only JSONL log of LLM calls and tool calls.

The file is the source for report numbers. Callers must not rewrite it.
Personal names, phones, emails and licence numbers are stripped first.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from servicemate.redact import redact


class JsonlLog:
    def __init__(self, path: Path, names: list[str] | None = None, context: dict | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.names = list(names or [])
        # Added to every line, e.g. run_id, case_id and turn_no from the eval
        # runner, so each report number can be traced to the case it came from.
        self.context: dict = dict(context or {})

    def write(self, event: dict) -> None:
        payload = {"ts": datetime.now(timezone.utc).isoformat()}
        payload.update(self.context)
        payload.update(event)
        line = json.dumps(payload, ensure_ascii=True, default=str)
        line = redact(line, self.names)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def reset(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
