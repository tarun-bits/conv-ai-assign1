"""The fixed test plan covers what the brief asks for (section 6)."""

from __future__ import annotations

from servicemate.evalrunner import load_cases

REQUIRED = {"missing_details", "multi_ask", "out_of_scope", "multi_step", "business_rule", "returning_customer"}
END_STATE_KEYS = {"pickup_count", "db_status", "new_reservations"}


def test_size_and_categories():
    cases = load_cases()
    assert len(cases) >= 30
    assert REQUIRED <= {case["category"] for case in cases}
    assert len({case["id"] for case in cases}) == len(cases)


def test_mixed_language_share_is_at_least_30_percent():
    cases = load_cases()
    mixed = sum(1 for case in cases if case["language"] == "mixed")
    assert mixed / len(cases) >= 0.30


def test_every_multi_step_case_states_the_data_end_state():
    for case in load_cases():
        if case["category"] not in {"multi_step", "restart"}:
            continue
        keys = {key for turn in case["turns"] for key in (turn.get("expect") or {})}
        assert keys & END_STATE_KEYS, case["id"]


def test_returning_customer_has_three_sessions_on_different_dates():
    for case in load_cases():
        if case["category"] == "returning_customer":
            dates = [session["session_date"] for session in case["sessions"]]
            assert len(dates) >= 3 and len(set(dates)) == len(dates)


def test_pairs_point_both_ways():
    cases = {case["id"]: case for case in load_cases()}
    for case_id, case in cases.items():
        if case.get("pair"):
            twin = cases[case["pair"]]
            assert twin.get("pair") == case_id, case_id
            assert twin["language"] != case["language"], case_id
