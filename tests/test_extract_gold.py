"""The extraction answer key matches the test plan, and the scorer works."""

from __future__ import annotations

from datetime import date

from servicemate.evalrunner import load_cases
from servicemate.extract_eval import load_gold, score


def _turn_texts(case: dict) -> list[str]:
    if case.get("sessions"):
        return [turn["text"] for session in case["sessions"] for turn in session["turns"]]
    return [turn["text"] for turn in case["turns"]]


def test_gold_texts_are_in_the_test_plan():
    cases = {case["id"]: case for case in load_cases()}
    for item in load_gold():
        assert _turn_texts(cases[item["case_id"]])[item["turn"]] == item["text"], item["case_id"]


def test_both_hard_groups_are_present():
    hard = [item["hard"] for item in load_gold()]
    assert hard.count("missing") >= 3 and hard.count("multi") >= 4


def test_score():
    gold = next(item for item in load_gold() if item["case_id"] == "BOOK-HI")
    good = {"intent": "book", "slots": {"location": "delhi", "pickup_date": "2026-12-11", "return_date": "2026-12-12", "car_class": "SUVs"}, "missing_slots": [], "confidence": 0.9}
    assert score(good, gold, date(2026, 12, 10))["slots_ok"]
    wrong_year = {**good, "slots": {**good["slots"], "pickup_date": "2025-12-11"}}
    assert not score(wrong_year, gold, date(2026, 12, 10))["slots_ok"]
    assert score(None, gold, date(2026, 12, 10))["json_valid"] is False
