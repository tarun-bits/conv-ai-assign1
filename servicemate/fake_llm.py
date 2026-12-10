"""Rule-based stand-in for the language model, for tests and dry runs only.

It answers the same message shapes the real model gets:

- extract / repair: the JSON from `language.analyze` on USER_TEXT
- react: the next action from `policy.decide_next` on the planner block
- respond / summarize: the text it was given

Nothing here is a model result. Use it to check that the dialogue manager,
tools, memory and the eval runner work, in seconds and without a GPU.
Report numbers must come from a run with SERVICEMATE_LLM=local.
"""

from __future__ import annotations

import json
import time
from datetime import date

from servicemate.llm import LLMResult
from servicemate.tokens import estimate_tokens

FAKE_MODEL_ID = "fake/rule-based"


def _line_value(text: str, label: str) -> str | None:
    for line in text.splitlines():
        if line.startswith(label):
            return line[len(label):].strip()
    return None


def _after_marker(text: str, marker: str) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip() == marker:
            return "\n".join(lines[index + 1 :]).strip()
    return ""


def _json_or(value: str | None, default):
    if not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


class FakeLLM:
    model_id = FAKE_MODEL_ID

    def load(self) -> None:
        return None

    def complete(self, *, messages: list[dict], purpose: str, temperature: float, max_tokens: int, top_p: float = 1.0) -> LLMResult:
        started = time.perf_counter()
        user = messages[-1]["content"] if messages else ""
        if purpose in {"extract", "repair"}:
            text = self._extract(user)
        elif purpose == "react":
            text = self._plan(user)
        else:
            text = user.replace("REPLY:", "", 1).strip()
        prompt = "\n".join(message.get("content") or "" for message in messages)
        return LLMResult(
            text=text,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
            latency_ms=(time.perf_counter() - started) * 1000,
            model=FAKE_MODEL_ID,
            purpose=purpose,
            temperature=temperature,
            tokenizer="fake",
        )

    def _extract(self, user: str) -> str:
        from servicemate.language import analyze

        session = _line_value(user, "SESSION_DATE:") or date.today().isoformat()
        text = _after_marker(user, "USER_TEXT:")
        understood = analyze(text, date.fromisoformat(session), enabled=True).to_json()
        return json.dumps(
            {
                "intent": understood["intent"],
                "subintents": understood["subintents"],
                "slots": understood["slots"],
                "missing_slots": understood["missing_slots"],
                "confidence": understood["confidence"],
            }
        )

    def _plan(self, user: str) -> str:
        from servicemate.policy import decide_next

        payload = {
            "intent": _line_value(user, "INTENT:") or "unknown",
            "subintents": _json_or(_line_value(user, "SUBINTENTS:"), []),
            "slots": _json_or(_line_value(user, "SLOTS:"), {}),
            "observations": _json_or(_line_value(user, "OBSERVATIONS:"), []),
            "failed_signatures": _json_or(_line_value(user, "FAILED_SIGNATURES:"), []),
        }
        return json.dumps(decide_next(payload))
