"""Score the model's extraction JSON against hand-written answers (Task 2a, 2b, 2d).

The full eval (evalrunner) measures the whole desk. There the language code
fills gaps and many turns never call the model, so prompts cannot be compared
fairly. This scorer sends every message in eval/extract_gold.py straight to
the model with the exact extract prompt the desk uses
(Dialogue.extraction_messages) and scores the raw JSON before any repair or
merge.

    python -m servicemate extract-eval --run-id x-fewshot --log logs/final.jsonl
    python -m servicemate extract-eval --run-id x-zeroshot --prompting zeroshot --log logs/final.jsonl
    python -m servicemate extract-eval --run-id x-t07 --temperature 0.7 --repeats 3 --log logs/final.jsonl

Each message writes one `extract_eval` line per repeat. report_tables reads them.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
from datetime import date
from pathlib import Path

from servicemate.config import GENERATION, ROOT, Settings
from servicemate.db import open_database
from servicemate.language import analyze
from servicemate.logutil import JsonlLog
from servicemate.validate import check_extract, is_business, parse_json_object

SLOT_KEYS = ("location", "pickup_date", "return_date", "car_class", "reservation_id")
MISSING_KEYS = ("location", "pickup_date", "return_date")


def load_gold(path: Path | None = None) -> list[dict]:
    target = Path(path) if path else ROOT / "eval" / "extract_gold.py"
    spec = importlib.util.spec_from_file_location("servicemate_extract_gold", target)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.items()


def score(obj: dict | None, item: dict, session: date) -> dict:
    """Score one model output against one gold item."""
    if not isinstance(obj, dict):
        return {
            "json_valid": False,
            "format_ok": False,
            "intent": None,
            "intent_ok": False,
            "slots_ok": False,
            "missing_ok": False if item.get("missing") is not None else None,
            "slot_errors": ["no JSON object"],
        }
    errors = check_extract(obj, session)  # also normalises case and plurals
    format_ok = not [error for error in errors if not is_business(error)]
    slots = obj.get("slots") if isinstance(obj.get("slots"), dict) else {}
    slot_errors = []
    for key in SLOT_KEYS:
        if key in item["ignore"]:
            continue
        want = item["slots"].get(key)
        got = slots.get(key)
        got = None if got in ("", None) else str(got)
        if got != want:
            slot_errors.append(f"{key}: {got!r} != {want!r}")
    missing_ok = None
    if item.get("missing") is not None:
        listed = obj.get("missing_slots") if isinstance(obj.get("missing_slots"), list) else []
        missing_ok = sorted(set(listed) & set(MISSING_KEYS)) == sorted(item["missing"])
    return {
        "json_valid": True,
        "format_ok": format_ok,
        "format_errors": [error for error in errors if not is_business(error)],
        "intent": obj.get("intent"),
        "intent_ok": obj.get("intent") == item["intent"],
        "slots_ok": not slot_errors,
        "missing_ok": missing_ok,
        "slot_errors": slot_errors,
    }


def _signature(obj: dict | None) -> str:
    if not isinstance(obj, dict):
        return "invalid"
    slots = obj.get("slots") if isinstance(obj.get("slots"), dict) else {}
    return json.dumps({"intent": obj.get("intent"), "slots": {key: slots.get(key) for key in SLOT_KEYS}}, sort_keys=True)


def run_extract_eval(
    settings: Settings,
    *,
    log_path: Path,
    run_id: str,
    repeats: int = 1,
    echo=print,
) -> dict:
    from servicemate.agent import Dialogue
    from servicemate.evalrunner import SETTING_FIELDS
    from servicemate.llm import build_llm

    gold = load_gold()
    llm = build_llm(settings)
    log = JsonlLog(log_path, context={"run_id": run_id})
    options = dict(GENERATION["extract"])
    if settings.temperature is not None:
        options["temperature"] = settings.temperature
    if settings.top_p is not None:
        options["top_p"] = settings.top_p
    log.write(
        {
            "event": "run_start",
            "kind": "extract_eval",
            "settings": {name: getattr(settings, name) for name in SETTING_FIELDS},
            "items": len(gold),
            "repeats": repeats,
            "temperature": options["temperature"],
            "top_p": options["top_p"],
        }
    )
    totals = {"items": 0, "intent_ok": 0, "slots_ok": 0, "json_valid": 0, "format_ok": 0, "unstable": 0}
    with tempfile.TemporaryDirectory() as tmp:
        db = open_database(Path(tmp) / "extract.db", reset=True)
        try:
            for index, item in enumerate(gold):
                session = date.fromisoformat(item["session_date"])
                dialogue = Dialogue(
                    db,
                    settings,
                    JsonlLog(Path(tmp) / "unused.jsonl"),
                    customer_id="CUST1001",
                    session_id=f"extract-{index}",
                    session_date=item["session_date"],
                    llm=llm,
                )
                code = analyze(item["text"], session, enabled=settings.language_enabled)
                messages = dialogue.extraction_messages(item["text"], code)
                signatures = set()
                for repeat in range(repeats):
                    result = llm.complete(
                        messages=messages,
                        purpose="extract",
                        temperature=options["temperature"],
                        top_p=options["top_p"],
                        max_tokens=options["max_tokens"],
                    )
                    obj = parse_json_object(result.text)
                    scored = score(obj, item, session)
                    signatures.add(_signature(obj))
                    log.write(
                        {
                            "event": "extract_eval",
                            "case_id": item["case_id"],
                            "turn": item["turn"],
                            "language": code.language,
                            "hard": item["hard"],
                            "repeat": repeat,
                            "model": result.model,
                            "prompting": settings.prompting,
                            "prompt_version": settings.prompt_version,
                            "language_code": settings.language_code,
                            "temperature": options["temperature"],
                            "top_p": options["top_p"],
                            "prompt_tokens": result.prompt_tokens,
                            "completion_tokens": result.completion_tokens,
                            "latency_ms": round(result.latency_ms, 3),
                            **scored,
                        }
                    )
                    if repeat == 0:
                        totals["items"] += 1
                        for key in ("intent_ok", "slots_ok", "json_valid", "format_ok"):
                            totals[key] += 1 if scored[key] else 0
                        mark = "ok " if scored["intent_ok"] and scored["slots_ok"] else "BAD"
                        echo(f"{mark} {item['case_id']:<16} intent={scored['intent']!s:<12} {'; '.join(scored['slot_errors'])}")
                if len(signatures) > 1:
                    totals["unstable"] += 1
        finally:
            db.close()
    log.write({"event": "run_end", "kind": "extract_eval", **totals})
    echo(
        f"\n{run_id}: intent {totals['intent_ok']}/{totals['items']}, slots {totals['slots_ok']}/{totals['items']}, "
        f"JSON {totals['json_valid']}/{totals['items']}, format {totals['format_ok']}/{totals['items']}"
        + (f", changed across repeats {totals['unstable']}/{totals['items']}" if repeats > 1 else "")
    )
    return totals
