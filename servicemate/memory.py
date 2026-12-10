"""Short-term memory, long-term memory, privacy and the token budget.

Short-term strategies
- window: keep the last N messages only
- summary: keep an extractive summary of older messages plus the last turns

Long-term retrieval
- exact: customer id is always the filter; a reservation id or an exact fact
  key/value in the query is placed first
- similarity: cosine over tokenizer-hash embeddings of the canonicalized text
  (o200k token ids, mean pooled). Hinglish is canonicalized before this step
- recency: newest fact first, the simpler ranker used for comparison

Forget deletes the fact from the semantic store, from episodic notes tagged
with that fact, from the saved state of every session of that customer
(slots, pending consent, running summary) and from the messages that stated
it. It then writes a tombstone holding only a hash of the value, so the
running summary cannot pick the value up again from older messages, without
the tombstone itself storing the forgotten value. A later process must not
see the fact.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date

import numpy as np

from servicemate.config import (
    CONTEXT_BUDGET,
    MEMORY_TOKEN_CAP,
    REPLY_RESERVE,
    SHORT_TERM_WINDOW,
    STATE_TOKEN_CAP,
    SUMMARY_RECENT_TURNS,
    SYSTEM_TOKEN_CAP,
)
from servicemate.db import Database, parse_date
from servicemate.tokens import encoder_for, estimate_tokens


PREFERENCE_WORDS = ("prefer", "preferred", "pasand", "usual")


def value_hash(value: str) -> str:
    return hashlib.sha256(str(value).strip().lower().encode("utf-8")).hexdigest()[:16]


def forgotten_hashes(db: Database, customer_id: str) -> set[str]:
    rows = db.conn.execute(
        "SELECT value_hash FROM memory_tombstones WHERE customer_id=? AND value_hash IS NOT NULL",
        (customer_id,),
    ).fetchall()
    return {row["value_hash"] for row in rows}


def render_short_term(messages: list[dict], strategy: str, running_summary: str = "", blocked: set[str] | None = None) -> dict:
    if strategy == "window":
        kept = messages[-SHORT_TERM_WINDOW:]
        return {
            "strategy": "window",
            "summary": "",
            "messages": kept,
            "dropped": max(0, len(messages) - len(kept)),
            "text": _format_messages(kept),
        }
    recent = messages[-SUMMARY_RECENT_TURNS:]
    older = messages[:-SUMMARY_RECENT_TURNS] if len(messages) > SUMMARY_RECENT_TURNS else []
    items = _summary_items(running_summary) + _summary_items(_extractive_summary(older))
    kept: list[str] = []
    for item in items:
        if item not in kept and value_hash(item) not in (blocked or set()):
            kept.append(item)
    summary = ("mentioned " + ", ".join(kept)) if kept else ""
    parts = []
    if summary:
        parts.append("Earlier in this session: " + summary)
    parts.append(_format_messages(recent))
    return {
        "strategy": "summary",
        "summary": summary,
        "messages": recent,
        "dropped": len(older),
        "text": "\n".join(part for part in parts if part),
    }


def _summary_items(summary: str) -> list[str]:
    items: list[str] = []
    for chunk in re.split(r"\bmentioned\b", summary or ""):
        for item in chunk.split(","):
            item = item.strip()
            if item:
                items.append(item)
    return items


def _format_messages(messages: list[dict]) -> str:
    return "\n".join(f"{item['role']}: {item['content']}" for item in messages)


def _extractive_summary(messages: list[dict]) -> str:
    text = " ".join(item["content"] for item in messages)
    kept: list[str] = []
    for match in re.findall(r"\b(?:at|in|near)\s+([A-Z][a-zA-Z]+)", text):
        if match not in kept:
            kept.append(match)
    for match in re.findall(r"\b20\d{2}-\d{2}-\d{2}\b", text):
        if match not in kept:
            kept.append(match)
    for word in ("economy", "sedan", "suv", "luxury", "compact"):
        if word in text.lower() and word not in kept:
            kept.append(word)
    if not kept:
        return ""
    return "mentioned " + ", ".join(kept)


def save_fact(db: Database, customer_id: str, key: str, value: str, on_date: str) -> None:
    db.conn.execute("DELETE FROM memory_tombstones WHERE customer_id=? AND fact_key=?", (customer_id, key))
    db.conn.execute(
        """
        INSERT INTO semantic_memory (customer_id, fact_key, fact_value, updated_on)
        VALUES (?,?,?,?)
        ON CONFLICT(customer_id, fact_key) DO UPDATE SET
            fact_value=excluded.fact_value,
            updated_on=excluded.updated_on
        """,
        (customer_id, key, value, on_date),
    )
    db.conn.execute(
        """
        INSERT INTO episodic_memory
        (customer_id, event_type, summary, event_date, entity_id, fact_key)
        VALUES (?, 'preference_saved', ?, ?, NULL, ?)
        """,
        (customer_id, f"{key} set to {value}", on_date, key),
    )
    db.conn.commit()


def forget_fact(db: Database, customer_id: str, key: str, on_date: str) -> dict:
    row = db.conn.execute(
        "SELECT fact_value FROM semantic_memory WHERE customer_id=? AND fact_key=?",
        (customer_id, key),
    ).fetchone()
    value = row["fact_value"] if row else ""
    db.conn.execute(
        "DELETE FROM semantic_memory WHERE customer_id=? AND fact_key=?",
        (customer_id, key),
    )
    db.conn.execute(
        "DELETE FROM episodic_memory WHERE customer_id=? AND fact_key=?",
        (customer_id, key),
    )
    if value:
        db.conn.execute(
            """
            DELETE FROM episodic_memory
            WHERE customer_id=? AND summary LIKE ?
            """,
            (customer_id, f"%{key}%{value}%"),
        )
    db.conn.execute(
        """
        INSERT INTO memory_tombstones (customer_id, fact_key, forgotten_on, value_hash)
        VALUES (?,?,?,?)
        ON CONFLICT(customer_id, fact_key) DO UPDATE SET
            forgotten_on=excluded.forgotten_on,
            value_hash=excluded.value_hash
        """,
        (customer_id, key, on_date, value_hash(value) if value else None),
    )
    states_cleaned = _clean_session_states(db, customer_id, key, value)
    scrubbed = 0
    if value:
        # Only messages that stated the preference. A booking confirmation
        # that mentions "sedan" is a past event, not the forgotten fact.
        scrubbed = db.scrub_messages(customer_id, value, only_if_any=PREFERENCE_WORDS)
    db.conn.commit()
    return {"forgotten": key, "value": value, "messages_scrubbed": scrubbed, "states_cleaned": states_cleaned}


def clean_state(state: dict, key: str, value: str) -> bool:
    """Remove a forgotten fact from one conversation state. True if changed."""
    changed = False
    slots = state.get("slots") or {}
    if key == "preferred_car_class" and value and str(slots.get("car_class", "")).lower() == value.lower():
        slots.pop("car_class", None)
        changed = True
    if key == "preferred_car_class" and slots.pop("use_preference", None):
        changed = True
    pending = state.get("consent_pending") or {}
    if pending.get("fact_key") == key:
        state["consent_pending"] = None
        changed = True
    summary = state.get("running_summary") or ""
    if value and value.lower() in summary.lower():
        items = [item for item in _summary_items(summary) if item.lower() != value.lower()]
        state["running_summary"] = ("mentioned " + ", ".join(items)) if items else ""
        changed = True
    return changed


def _clean_session_states(db: Database, customer_id: str, key: str, value: str) -> int:
    rows = db.conn.execute(
        "SELECT session_id, state_json FROM sessions WHERE customer_id=?",
        (customer_id,),
    ).fetchall()
    changed = 0
    for row in rows:
        state = json.loads(row["state_json"])
        if clean_state(state, key, value):
            db.conn.execute(
                "UPDATE sessions SET state_json=? WHERE session_id=?",
                (json.dumps(state, ensure_ascii=True), row["session_id"]),
            )
            changed += 1
    return changed


def semantic_facts(db: Database, customer_id: str) -> list[dict]:
    rows = db.conn.execute(
        """
        SELECT fact_key, fact_value, updated_on FROM semantic_memory
        WHERE customer_id=? ORDER BY fact_key
        """,
        (customer_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def episodes(db: Database, customer_id: str) -> list[dict]:
    rows = db.conn.execute(
        """
        SELECT event_type, summary, event_date, entity_id, fact_key
        FROM episodic_memory WHERE customer_id=? ORDER BY id
        """,
        (customer_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def add_episode(
    db: Database,
    customer_id: str,
    event_type: str,
    summary: str,
    event_date: str,
    entity_id: str | None = None,
) -> None:
    db.conn.execute(
        """
        INSERT INTO episodic_memory
        (customer_id, event_type, summary, event_date, entity_id, fact_key)
        VALUES (?,?,?,?,?, NULL)
        """,
        (customer_id, event_type, summary, event_date, entity_id),
    )
    db.conn.commit()


def _recency_key(updated_on: str) -> int:
    try:
        return date.fromisoformat(updated_on).toordinal()
    except ValueError:
        return 0


_TOKEN_VECTORS: dict[int, np.ndarray] = {}
_EMBED_DIM = 64


def _token_vector(token_id: int) -> np.ndarray:
    cached = _TOKEN_VECTORS.get(token_id)
    if cached is None:
        cached = np.random.default_rng(token_id).normal(size=_EMBED_DIM)
        norm = np.linalg.norm(cached)
        cached = cached / norm if norm else cached
        _TOKEN_VECTORS[token_id] = cached
    return cached


def embed_text(text: str) -> np.ndarray:
    """Mean-pool fixed vectors for o200k token ids, then L2-normalize."""
    ids = encoder_for().encode((text or "").lower())
    if not ids:
        return np.zeros(_EMBED_DIM)
    vec = np.zeros(_EMBED_DIM)
    for token_id in ids:
        vec += _token_vector(token_id)
    vec /= len(ids)
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.dot(left, right))


def _document(fact: dict) -> str:
    key = str(fact.get("fact_key", "")).replace("_", " ")
    value = str(fact.get("fact_value", ""))
    entity = str(fact.get("entity_id") or "")
    return f"{key} {value} {entity}".strip()


def _exact_hit(fact: dict, query: str) -> bool:
    hay = query.lower()
    entity = str(fact.get("entity_id") or "")
    if entity and entity.lower() in hay:
        return True
    value = str(fact.get("fact_value") or "").lower()
    key = str(fact.get("fact_key") or "").replace("_", " ").lower()
    if value and value in hay:
        return True
    if key and key in hay:
        return True
    return False


def canonical_query(query: str, session_date: str | None) -> str:
    if not query or not session_date or query.lstrip().startswith(("{", "STATE")):
        return query or ""
    from servicemate.language import analyze

    parsed = analyze(query, parse_date(session_date), enabled=True)
    return f"{parsed.canonical} {query}".strip()


def rank_facts(facts: list[dict], query: str, strategy: str) -> list[dict]:
    if not facts:
        return []
    if strategy == "recency":
        return sorted(facts, key=lambda fact: _recency_key(fact.get("updated_on", "")), reverse=True)
    query_vec = embed_text(query)
    scored = []
    for fact in facts:
        score = cosine(query_vec, embed_text(_document(fact)))
        if _exact_hit(fact, query):
            score += 1.0
        scored.append((score, _recency_key(fact.get("updated_on", "")), fact))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [fact for _, _, fact in scored]


def render_memory(db: Database, customer_id: str, query: str, strategy: str, session_date: str | None = None) -> str:
    ranked_query = canonical_query(query, session_date)
    facts = rank_facts(semantic_facts(db, customer_id), ranked_query, strategy)
    episode_rows = []
    for event in episodes(db, customer_id):
        episode_rows.append(
            {
                "fact_key": event.get("event_type") or "",
                "fact_value": event.get("summary") or "",
                "updated_on": event.get("event_date") or "",
                "entity_id": event.get("entity_id"),
                "summary": event.get("summary") or "",
            }
        )
    ranked_events = rank_facts(episode_rows, ranked_query, strategy)[:3]
    lines = [f"{fact['fact_key']}={fact['fact_value']}" for fact in facts]
    lines.extend(f"event={event['summary']}" for event in ranked_events if event.get("summary"))
    text = "\n".join(lines)
    if estimate_tokens(text) > MEMORY_TOKEN_CAP:
        kept = []
        for line in lines:
            trial = "\n".join(kept + [line])
            if estimate_tokens(trial) > MEMORY_TOKEN_CAP:
                break
            kept.append(line)
        text = "\n".join(kept)
    return text


def recall_text(db: Database, customer_id: str) -> str:
    facts = semantic_facts(db, customer_id)
    events = [item for item in episodes(db, customer_id) if item.get("fact_key") in (None, "")]
    lines = ["Here is what I have saved for your account."]
    if facts:
        lines.append("Preferences:")
        for fact in facts:
            label = fact["fact_key"].replace("_", " ")
            lines.append(f"- {label}: {fact['fact_value']}")
    else:
        lines.append("Preferences: none.")
    lines.append("Past events:")
    if events:
        for event in events:
            lines.append(f"- {event['summary']}")
    else:
        lines.append("- none")
    return "\n".join(lines)


def trim_context(parts: dict, strategy: str, budget: int = CONTEXT_BUDGET) -> dict:
    """Fit system, state, memory and history into the context budget.

    `drop_history_first` removes the oldest history lines, then memory lines.
    `drop_memory_first` does the opposite. The reply reserve is not spent here.
    """
    usable = budget - REPLY_RESERVE
    system = parts.get("system", "")
    if estimate_tokens(system) > SYSTEM_TOKEN_CAP:
        system = _cut_to_tokens(system, SYSTEM_TOKEN_CAP)
    state = parts.get("state", "")
    if estimate_tokens(state) > STATE_TOKEN_CAP:
        state = _cut_to_tokens(state, STATE_TOKEN_CAP)
    memory_lines = [line for line in parts.get("memory", "").splitlines() if line]
    history_lines = [line for line in parts.get("history", "").splitlines() if line]
    hint = parts.get("hint", "")

    def size(mem: list[str], hist: list[str]) -> int:
        body = "\n".join([system, state, "\n".join(mem), "\n".join(hist), hint])
        return estimate_tokens(body)

    history_before = len(history_lines)
    memory_before = len(memory_lines)
    if strategy == "drop_memory_first":
        while memory_lines and size(memory_lines, history_lines) > usable:
            memory_lines.pop()
        while history_lines and size(memory_lines, history_lines) > usable:
            history_lines.pop(0)
    else:
        while history_lines and size(memory_lines, history_lines) > usable:
            history_lines.pop(0)
        while memory_lines and size(memory_lines, history_lines) > usable:
            memory_lines.pop()
    return {
        "history_lines_cut": history_before - len(history_lines),
        "memory_lines_cut": memory_before - len(memory_lines),
        "part_tokens": {
            "system": estimate_tokens(system),
            "state": estimate_tokens(state),
            "memory": estimate_tokens("\n".join(memory_lines)),
            "history": estimate_tokens("\n".join(history_lines)),
            "hint": estimate_tokens(hint),
        },
        "system": system,
        "state": state,
        "memory": "\n".join(memory_lines),
        "history": "\n".join(history_lines),
        "hint": hint,
        "tokens": size(memory_lines, history_lines),
        "budget": usable,
        "strategy": strategy,
    }


def _cut_to_tokens(text: str, cap: int) -> str:
    words = text.split()
    kept: list[str] = []
    for word in words:
        trial = " ".join(kept + [word])
        if estimate_tokens(trial) > cap:
            break
        kept.append(word)
    return " ".join(kept)
