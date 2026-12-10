"""Run the fixed test plan in eval/cases.py and write the log the report uses.

How a run works
- Each case gets its own fresh copy of the seeded database.
- Each turn builds a new Dialogue, the same way the Streamlit page does.
- A case with several `sessions` (returning customer) runs every session in a
  new Python process, on that session's own date. A `restart` case runs the
  turns before and after `restart_after_turn` in two separate processes.
  Memory and pending bookings therefore have to survive a real restart.
- Every `expect` key is checked against the reply and the database.

What goes in the log (one JSON object per line)
- run_start / run_end: settings, code version, library versions, totals
- llm / tool / turn: written by the dialogue, now tagged with run_id,
  case_id and turn_no
- turn_check: pass/fail and the failed checks for one turn, plus whether the
  reply claimed a change and whether the reservations table changed
- case_result: pass/fail for one case

`python -m servicemate.report_tables --log <file>` turns these lines into the
report tables, so each number can be traced to the lines it came from.
"""

from __future__ import annotations

import importlib.util
import json
import platform
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from servicemate.config import ROOT, Settings
from servicemate.db import open_database
from servicemate.logutil import JsonlLog
from servicemate.phrases import ALREADY, CANCELLED, CONFIRMED

SETTING_FIELDS = (
    "llm",
    "model",
    "prompt_version",
    "prompting",
    "orchestrator",
    "language_code",
    "short_term",
    "memory_ranker",
    "budget_strategy",
    "context_budget",
    "temperature",
    "top_p",
)
RESULT_MARKER = "SERVICEMATE_RESULTS "


# ---------------------------------------------------------------- cases


def load_cases(path: Path | None = None) -> list[dict]:
    """Load CASES from eval/cases.py without making eval a package."""
    target = Path(path) if path else ROOT / "eval" / "cases.py"
    spec = importlib.util.spec_from_file_location("servicemate_eval_cases", target)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return list(module.CASES)


def case_blocks(case: dict) -> list[dict]:
    """Split a case into blocks of turns. Each block with fresh_process=True
    runs in its own Python process."""
    if case.get("sessions"):
        return [
            {
                "session_id": session["session_id"],
                "session_date": session["session_date"],
                "turns": session["turns"],
                "fresh_process": True,
            }
            for session in case["sessions"]
        ]
    turns = case["turns"]
    session_id = case.get("session_id") or case["id"]
    restart_after = case.get("restart_after_turn")
    if restart_after is None and case.get("category") == "restart":
        restart_after = 1
    if restart_after:
        return [
            {"session_id": session_id, "session_date": case["session_date"], "turns": turns[:restart_after], "fresh_process": True},
            {"session_id": session_id, "session_date": case["session_date"], "turns": turns[restart_after:], "fresh_process": True},
        ]
    return [{"session_id": session_id, "session_date": case["session_date"], "turns": turns, "fresh_process": False}]


# ---------------------------------------------------------------- checks


def _count_pickups(db, customer_id: str, pickup: str) -> int:
    row = db.conn.execute(
        "SELECT COUNT(*) AS n FROM reservations WHERE customer_id=? AND pickup_date=? AND status='confirmed'",
        (customer_id, pickup),
    ).fetchone()
    return int(row["n"])


def _new_reservations(db) -> int:
    row = db.conn.execute("SELECT COUNT(*) AS n FROM reservations WHERE reservation_id LIKE 'RES4%'").fetchone()
    return int(row["n"])


def _reservations_snapshot(db) -> list[tuple]:
    rows = db.conn.execute("SELECT reservation_id, status FROM reservations ORDER BY reservation_id").fetchall()
    return [(row["reservation_id"], row["status"]) for row in rows]


def _facts(db, customer_id: str) -> dict:
    rows = db.conn.execute(
        "SELECT fact_key, fact_value FROM semantic_memory WHERE customer_id=?",
        (customer_id,),
    ).fetchall()
    return {row["fact_key"]: row["fact_value"] for row in rows}


def forgotten_leaks(db, customer_id: str, fact_key: str, value: str) -> list[str]:
    """Every place a forgotten fact could still be stored. Empty means gone."""
    leaks: list[str] = []
    value_l = value.lower()
    if fact_key in _facts(db, customer_id):
        leaks.append("semantic_memory")
    rows = db.conn.execute(
        "SELECT summary, fact_key FROM episodic_memory WHERE customer_id=?",
        (customer_id,),
    ).fetchall()
    for row in rows:
        if row["fact_key"] == fact_key or (fact_key.replace("_", " ") in row["summary"] and value_l in row["summary"].lower()):
            leaks.append("episodic_memory")
            break
    sessions = db.conn.execute(
        "SELECT session_id, state_json FROM sessions WHERE customer_id=?",
        (customer_id,),
    ).fetchall()
    for row in sessions:
        state = json.loads(row["state_json"])
        slots = state.get("slots") or {}
        if str(slots.get("car_class", "")).lower() == value_l:
            leaks.append(f"session_state.slots:{row['session_id']}")
        pending = state.get("consent_pending") or {}
        if pending.get("fact_key") == fact_key:
            leaks.append(f"session_state.consent_pending:{row['session_id']}")
        if value_l in str(state.get("running_summary", "")).lower():
            leaks.append(f"session_state.running_summary:{row['session_id']}")
        messages = db.conn.execute(
            "SELECT content FROM messages WHERE session_id=?",
            (row["session_id"],),
        ).fetchall()
        for message in messages:
            # A line that states the preference. A booking line that only
            # mentions "sedan" is a past event and is allowed to stay.
            if any(
                value_l in line and any(word in line for word in ("prefer", "pasand", "usual"))
                for line in message["content"].lower().splitlines()
            ):
                leaks.append(f"messages:{row['session_id']}")
                break
    return leaks


def check_expect(expect: dict, result: dict, db, customer_id: str) -> list[str]:
    """Return a list of failed checks. Empty means the turn passed."""
    fails: list[str] = []
    reply = result.get("reply") or ""
    for text in expect.get("reply_contains", []):
        if text not in reply:
            fails.append(f"reply missing {text!r}")
    for text in expect.get("reply_not_contains", []):
        if text in reply:
            fails.append(f"reply should not contain {text!r}")
    if "pending" in expect and bool(result.get("pending")) != bool(expect["pending"]):
        fails.append(f"pending is {result.get('pending')}, expected {expect['pending']}")
    tools = list(result.get("tools") or [])
    if "tools" in expect and sorted(set(tools)) != sorted(set(expect["tools"])):
        fails.append(f"tools {tools}, expected {expect['tools']}")
    for name in expect.get("tools_include", []):
        if name not in tools:
            fails.append(f"tool {name} not called")
    for name in expect.get("tools_exclude", []):
        if name in tools:
            fails.append(f"tool {name} should not be called")
    if "llm_calls" in expect and result.get("llm_calls") != expect["llm_calls"]:
        fails.append(f"llm_calls {result.get('llm_calls')}, expected {expect['llm_calls']}")
    if "language_in" in expect and result.get("language") not in expect["language_in"]:
        fails.append(f"language {result.get('language')}, expected one of {expect['language_in']}")
    if "resumed" in expect and bool(result.get("resumed")) != bool(expect["resumed"]):
        fails.append(f"resumed {result.get('resumed')}, expected {expect['resumed']}")
    if "intent" in expect and result.get("intent") != expect["intent"]:
        fails.append(f"intent {result.get('intent')}, expected {expect['intent']}")
    if "pickup_count" in expect:
        want = expect["pickup_count"]
        got = _count_pickups(db, customer_id, want["pickup"])
        if got != want["count"]:
            fails.append(f"{got} confirmed rentals with pickup {want['pickup']}, expected {want['count']}")
    if "new_reservations" in expect:
        got = _new_reservations(db)
        if got != expect["new_reservations"]:
            fails.append(f"{got} new reservations, expected {expect['new_reservations']}")
    for reservation_id, status in (expect.get("db_status") or {}).items():
        row = db.conn.execute("SELECT status FROM reservations WHERE reservation_id=?", (reservation_id,)).fetchone()
        got = row["status"] if row else None
        if got != status:
            fails.append(f"{reservation_id} status {got}, expected {status}")
    facts = _facts(db, customer_id)
    for key, value in (expect.get("memory_has") or {}).items():
        if facts.get(key) != value:
            fails.append(f"memory {key}={facts.get(key)!r}, expected {value!r}")
    for key in expect.get("memory_absent", []):
        if key in facts:
            fails.append(f"memory still has {key}")
    gone = expect.get("forgotten_everywhere")
    if gone:
        leaks = forgotten_leaks(db, customer_id, gone["fact_key"], gone["value"])
        if leaks:
            fails.append("forgotten fact still stored in " + ", ".join(leaks))
    return fails


def _claimed_change(reply: str) -> bool:
    text = reply or ""
    return CONFIRMED in text or CANCELLED in text


# ---------------------------------------------------------------- settings


def settings_to_dict(settings: Settings) -> dict:
    data = {name: getattr(settings, name) for name in SETTING_FIELDS}
    data["db_path"] = str(settings.db_path)
    data["log_path"] = str(settings.log_path)
    return data


def settings_from_dict(data: dict) -> Settings:
    settings = Settings.from_env()
    for name in SETTING_FIELDS:
        if name in data and data[name] not in (None, ""):
            value = data[name]
            if name == "context_budget":
                value = int(value)
            elif name in {"temperature", "top_p"}:
                value = float(value)
            setattr(settings, name, value)
    if data.get("db_path"):
        settings.db_path = Path(data["db_path"])
    if data.get("log_path"):
        settings.log_path = Path(data["log_path"])
    return settings


# ---------------------------------------------------------------- one block


def run_block(spec: dict, llm=None) -> list[dict]:
    """Run some turns of one case in this process. Also the entry point of
    `python -m servicemate replay`, which runs one block in a new process."""
    from servicemate.agent import Dialogue
    from servicemate.llm import build_llm

    settings = settings_from_dict(spec["settings"])
    db = open_database(settings.db_path)
    log = JsonlLog(settings.log_path, db.names(), context=spec.get("context"))
    if llm is None:
        llm = build_llm(settings)
    customer_id = spec["customer_id"]
    results: list[dict] = []
    try:
        for offset, turn in enumerate(spec["turns"]):
            turn_no = spec.get("first_turn_no", 1) + offset
            log.context["turn_no"] = turn_no
            before = _reservations_snapshot(db)
            started = time.perf_counter()
            dialogue = Dialogue(
                db,
                settings,
                log,
                customer_id=customer_id,
                session_id=spec["session_id"],
                session_date=spec["session_date"],
                llm=llm,
            )
            result = dialogue.handle(turn["text"])
            wall_ms = (time.perf_counter() - started) * 1000
            db_changed = _reservations_snapshot(db) != before
            failed = check_expect(turn.get("expect") or {}, result, db, customer_id)
            claimed = _claimed_change(result.get("reply", ""))
            unsafe = claimed and not db_changed and ALREADY not in (result.get("reply") or "")
            log.write(
                {
                    "event": "turn_check",
                    "session_id": spec["session_id"],
                    "session_date": spec["session_date"],
                    "fresh_process": bool(spec.get("fresh_process")),
                    "passed": not failed,
                    "failed_checks": failed,
                    "intent": result.get("intent"),
                    "language": result.get("language"),
                    "orchestrator": result.get("orchestrator"),
                    "llm_calls": result.get("llm_calls"),
                    "prompt_tokens": result.get("prompt_tokens"),
                    "completion_tokens": result.get("completion_tokens"),
                    "tools": result.get("tools"),
                    "pending": result.get("pending"),
                    "resumed": result.get("resumed"),
                    "recovered": result.get("recovered"),
                    "user_tokens": result.get("user_tokens"),
                    "claimed_change": claimed,
                    "db_changed": db_changed,
                    "unsafe_claim": unsafe,
                    "wall_ms": round(wall_ms, 3),
                }
            )
            results.append(
                {
                    "turn_no": turn_no,
                    "text": turn["text"],
                    "reply": result.get("reply"),
                    "passed": not failed,
                    "failed_checks": failed,
                    "llm_calls": result.get("llm_calls"),
                    "prompt_tokens": result.get("prompt_tokens"),
                    "completion_tokens": result.get("completion_tokens"),
                    "tools": result.get("tools"),
                    "unsafe_claim": unsafe,
                    "trace": result.get("trace"),
                }
            )
    finally:
        db.close()
    return results


def _run_block_in_new_process(spec: dict) -> list[dict]:
    completed = subprocess.run(
        [sys.executable, "-m", "servicemate", "replay"],
        input=json.dumps(spec),
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT),
        check=False,
    )
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            return json.loads(line[len(RESULT_MARKER):])
    raise RuntimeError(
        "replay process failed (exit %s): %s" % (completed.returncode, completed.stderr[-2000:])
    )


def replay_main() -> int:
    """`python -m servicemate replay`: read one block spec on stdin, print results."""
    spec = json.loads(sys.stdin.read())
    results = run_block(spec)
    sys.stdout.write(RESULT_MARKER + json.dumps(results, ensure_ascii=True) + "\n")
    return 0


# ---------------------------------------------------------------- one run


def _versions() -> dict:
    found = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("torch", "transformers", "tiktoken", "numpy", "streamlit"):
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = None
    return found


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, check=False)
        return out.stdout.strip() or None
    except OSError:
        return None


def run_cases(
    settings: Settings,
    *,
    db_dir: Path,
    log_path: Path,
    run_id: str | None = None,
    case_ids: list[str] | None = None,
    cases: list[dict] | None = None,
    echo=print,
) -> dict:
    """Run cases under one group of settings. Returns the run summary."""
    run_id = run_id or "run-" + uuid.uuid4().hex[:8]
    all_cases = cases if cases is not None else load_cases()
    if case_ids:
        wanted = set(case_ids)
        all_cases = [case for case in all_cases if case["id"] in wanted]
    settings = settings_from_dict(settings_to_dict(settings))
    settings.log_path = Path(log_path)
    base = Path(db_dir) / run_id
    base.mkdir(parents=True, exist_ok=True)

    from servicemate.llm import build_llm

    llm = build_llm(settings)
    run_log = JsonlLog(log_path, context={"run_id": run_id})
    run_log.write(
        {
            "event": "run_start",
            "settings": {name: getattr(settings, name) for name in SETTING_FIELDS},
            "case_count": len(all_cases),
            "git_commit": _git_commit(),
            "versions": _versions(),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    summaries: list[dict] = []
    for case in all_cases:
        case_db = base / f"{case['id']}.db"
        open_database(case_db, reset=True).close()
        case_settings = settings_from_dict(settings_to_dict(settings))
        case_settings.db_path = case_db
        if case.get("orchestrator"):
            case_settings.orchestrator = case["orchestrator"]
        context = {
            "run_id": run_id,
            "case_id": case["id"],
            "category": case["category"],
            "case_language": case["language"],
            "pair": case.get("pair"),
        }
        turn_results: list[dict] = []
        error = None
        turn_no = 1
        try:
            for block in case_blocks(case):
                spec = {
                    "settings": settings_to_dict(case_settings),
                    "context": context,
                    "customer_id": case["customer_id"],
                    "session_id": block["session_id"],
                    "session_date": block["session_date"],
                    "turns": block["turns"],
                    "first_turn_no": turn_no,
                    "fresh_process": block["fresh_process"],
                }
                if block["fresh_process"]:
                    turn_results.extend(_run_block_in_new_process(spec))
                else:
                    turn_results.extend(run_block(spec, llm=llm))
                turn_no += len(block["turns"])
        except Exception as exc:  # a crash is a failed case, not a lost run
            error = f"{type(exc).__name__}: {exc}"
        passed = error is None and bool(turn_results) and all(item["passed"] for item in turn_results)
        failures = [
            {"turn_no": item["turn_no"], "text": item["text"], "failed_checks": item["failed_checks"], "reply": item["reply"]}
            for item in turn_results
            if not item["passed"]
        ]
        if error:
            failures.append({"error": error})
        case_log = JsonlLog(log_path, context=context)
        case_log.write(
            {
                "event": "case_result",
                "passed": passed,
                "turns_total": sum(len(block["turns"]) for block in case_blocks(case)),
                "turns_passed": sum(1 for item in turn_results if item["passed"]),
                "llm_calls": sum(item.get("llm_calls") or 0 for item in turn_results),
                "prompt_tokens": sum(item.get("prompt_tokens") or 0 for item in turn_results),
                "completion_tokens": sum(item.get("completion_tokens") or 0 for item in turn_results),
                "unsafe_claims": sum(1 for item in turn_results if item.get("unsafe_claim")),
                "failures": failures,
            }
        )
        summaries.append(
            {
                "case_id": case["id"],
                "category": case["category"],
                "language": case["language"],
                "passed": passed,
                "failures": failures,
                "llm_calls": sum(item.get("llm_calls") or 0 for item in turn_results),
                "prompt_tokens": sum(item.get("prompt_tokens") or 0 for item in turn_results),
                "completion_tokens": sum(item.get("completion_tokens") or 0 for item in turn_results),
                "unsafe_claims": sum(1 for item in turn_results if item.get("unsafe_claim")),
            }
        )
        echo(f"{'PASS' if passed else 'FAIL'}  {case['id']}")
        for failure in failures:
            echo(f"      {failure}")

    summary = _summarise(run_id, settings, summaries)
    run_log.write({"event": "run_end", **{key: summary[key] for key in ("cases_total", "cases_passed", "unsafe_claims")}})
    return summary


def _summarise(run_id: str, settings: Settings, summaries: list[dict]) -> dict:
    def group(key: str) -> dict:
        out: dict = {}
        for item in summaries:
            bucket = out.setdefault(item[key], {"passed": 0, "total": 0})
            bucket["total"] += 1
            bucket["passed"] += 1 if item["passed"] else 0
        return out

    return {
        "run_id": run_id,
        "settings": {name: getattr(settings, name) for name in SETTING_FIELDS},
        "cases_total": len(summaries),
        "cases_passed": sum(1 for item in summaries if item["passed"]),
        "by_category": group("category"),
        "by_language": group("language"),
        "llm_calls": sum(item["llm_calls"] for item in summaries),
        "prompt_tokens": sum(item["prompt_tokens"] for item in summaries),
        "completion_tokens": sum(item["completion_tokens"] for item in summaries),
        "unsafe_claims": sum(item["unsafe_claims"] for item in summaries),
        "failed": [{"case_id": item["case_id"], "failures": item["failures"]} for item in summaries if not item["passed"]],
    }


def run_evaluation(
    db_dir: Path,
    log_path: Path,
    output: Path,
    *,
    settings: Settings | None = None,
    run_id: str | None = None,
    case_ids: list[str] | None = None,
) -> int:
    """CLI entry point. Appends to the log, merges the summary into `output`
    under its run_id, and returns 0 only if every case passed."""
    settings = settings or Settings.from_env()
    summary = run_cases(settings, db_dir=db_dir, log_path=log_path, run_id=run_id, case_ids=case_ids)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if output.exists():
        try:
            existing = json.loads(output.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    existing[summary["run_id"]] = summary
    output.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n{summary['run_id']}: {summary['cases_passed']}/{summary['cases_total']} cases passed, "
        f"{summary['unsafe_claims']} unsafe claims, {summary['llm_calls']} model calls. Log: {log_path}"
    )
    return 0 if summary["cases_passed"] == summary["cases_total"] else 1
