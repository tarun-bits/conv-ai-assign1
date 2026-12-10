"""Token budget and forget, without a model."""

from __future__ import annotations

from servicemate.db import open_database
from servicemate.memory import forget_fact, forgotten_hashes, render_short_term, save_fact, trim_context, value_hash
from servicemate.tokens import estimate_tokens


def _parts() -> dict:
    return {
        "system": "system rules " * 20,
        "state": "STATE: {}",
        "memory": "\n".join(f"fact_{i}=value {i}" for i in range(20)),
        "history": "\n".join(f"user: message number {i} about Bengaluru" for i in range(30)),
        "hint": "USER_TEXT: book a car",
    }


def test_drop_history_first_keeps_memory():
    budget = 500 + estimate_tokens("\n".join(_parts().values())) // 2  # reply reserve is 500
    kept = trim_context(_parts(), "drop_history_first", budget=budget)
    assert kept["tokens"] <= kept["budget"]
    assert kept["history_lines_cut"] > 0 and kept["memory_lines_cut"] == 0


def test_drop_memory_first_keeps_history():
    parts = _parts()
    # Over budget by about half the memory block, so cutting memory is enough.
    budget = 500 + estimate_tokens("\n".join(parts.values())) - estimate_tokens(parts["memory"]) // 2
    kept = trim_context(_parts(), "drop_memory_first", budget=budget)
    assert kept["tokens"] <= kept["budget"]
    assert kept["memory_lines_cut"] > 0 and kept["history_lines_cut"] == 0


def test_summary_does_not_bring_back_a_forgotten_value(tmp_path):
    db = open_database(tmp_path / "t.db", reset=True)
    save_fact(db, "CUST1001", "preferred_car_class", "sedan", "2026-12-10")
    forget_fact(db, "CUST1001", "preferred_car_class", "2026-12-11")
    blocked = forgotten_hashes(db, "CUST1001")
    assert value_hash("sedan") in blocked
    stored = db.conn.execute("SELECT * FROM memory_tombstones").fetchone()
    assert "sedan" not in " ".join(str(value) for value in tuple(stored))
    messages = [{"role": "user", "content": "I want a sedan in Bengaluru"}] * 3 + [{"role": "user", "content": "ok"}] * 2
    view = render_short_term(messages, "summary", "mentioned sedan, Bengaluru", blocked=blocked)
    assert "sedan" not in view["text"] and "Bengaluru" in view["text"]
    db.close()
