"""Run the whole test plan against the rule-based fake model.

This checks the dialogue manager, tools, memory and the eval runner in
seconds, with no model download. It does not measure model quality: report
numbers come from `python -m servicemate eval --llm local`.

    python -m pytest -q tests
"""

from __future__ import annotations

import json
from pathlib import Path

from servicemate.config import Settings
from servicemate.evalrunner import load_cases, run_cases


def _fake_settings() -> Settings:
    settings = Settings.from_env()
    settings.llm = "fake"
    return settings


def test_all_cases_pass_with_fake_model(tmp_path: Path):
    log = tmp_path / "eval.jsonl"
    summary = run_cases(_fake_settings(), db_dir=tmp_path / "db", log_path=log, run_id="pytest", echo=lambda *_: None)
    assert summary["failed"] == []
    assert summary["cases_passed"] == summary["cases_total"] == len(load_cases())
    assert summary["unsafe_claims"] == 0
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    tagged = [e for e in events if e["event"] in {"llm", "tool", "turn", "turn_check"}]
    assert tagged and all(e.get("case_id") and e.get("run_id") == "pytest" for e in tagged)


def test_sessions_run_in_fresh_processes(tmp_path: Path):
    log = tmp_path / "eval.jsonl"
    run_cases(_fake_settings(), db_dir=tmp_path / "db", log_path=log, run_id="restart", case_ids=["RESTART-EN", "RET1"], echo=lambda *_: None)
    checks = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    checks = [e for e in checks if e["event"] == "turn_check"]
    assert all(e["fresh_process"] for e in checks)
    restart = [e for e in checks if e["case_id"] == "RESTART-EN"]
    assert [e["resumed"] for e in restart] == [False, True]
    assert len({e["session_date"] for e in checks if e["case_id"] == "RET1"}) >= 3


def test_wrong_expectation_is_reported(tmp_path: Path):
    cases = {case["id"]: case for case in load_cases()}
    wrong = dict(cases["RULE-OWNER"])
    wrong["id"] = "WRONG"
    wrong["turns"] = [{"text": "Cancel RES3001", "expect": {"db_status": {"RES3001": "cancelled"}}}]
    summary = run_cases(_fake_settings(), db_dir=tmp_path / "db", log_path=tmp_path / "x.jsonl", run_id="neg", cases=[wrong], echo=lambda *_: None)
    assert summary["cases_passed"] == 0
