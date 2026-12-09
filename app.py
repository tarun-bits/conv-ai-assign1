"""ServiceMate desk. Run with: streamlit run app.py"""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from servicemate.agent import Dialogue
from servicemate.config import Settings
from servicemate.db import open_database
from servicemate.llm import LLMError, get_local_model
from servicemate.logutil import JsonlLog
from servicemate.memory import episodes, semantic_facts

SAMPLES = [
    "Book the cheapest SUV in Bengaluru from 2026-12-20 to 2026-12-22",
    "kal se parson tak dilli mein badi gaadi chahiye",
    "What are your hours?",
    "What do you remember about me?",
]


def apply_secrets() -> None:
    try:
        secrets = dict(st.secrets)
    except Exception:
        return
    for key, value in secrets.items():
        if isinstance(value, str) and key not in os.environ:
            os.environ[key] = value


def settings_for(model_id: str) -> Settings:
    apply_secrets()
    settings = Settings.from_env()
    settings.llm = "local"
    settings.model = model_id
    return settings


def account_rows(db):
    return db.conn.execute(
        "SELECT customer_id, display_name, home_city, license_valid_until FROM customers ORDER BY customer_id"
    ).fetchall()


def send(settings: Settings, customer_id: str, session_id: str, session_date: str, text: str) -> dict:
    db = open_database(settings.db_path)
    log = JsonlLog(settings.log_path, db.names())
    try:
        dialogue = Dialogue(
            db,
            settings,
            log,
            customer_id=customer_id,
            session_id=session_id,
            session_date=session_date,
            llm=get_local_model(settings.model),
        )
        return dialogue.handle(text)
    finally:
        db.close()


def snapshot(settings: Settings, customer_id: str, session_id: str) -> dict:
    db = open_database(settings.db_path)
    try:
        state = db.load_state(session_id) or {}
        messages = db.messages(session_id)
        reservations = db.conn.execute(
            """
            SELECT r.reservation_id, r.status, r.pickup_date, r.return_date, c.model_name, c.location
            FROM reservations r JOIN cars c ON c.car_id = r.car_id
            WHERE r.customer_id = ? ORDER BY r.pickup_date
            """,
            (customer_id,),
        ).fetchall()
        return {
            "messages": messages,
            "facts": semantic_facts(db, customer_id),
            "episodes": [item["summary"] for item in episodes(db, customer_id) if not item.get("fact_key")],
            "reservations": [dict(row) for row in reservations],
            "pending": bool(state.get("pending_action")),
        }
    finally:
        db.close()


def main() -> None:
    st.set_page_config(page_title="ServiceMate", layout="wide")
    st.title("ServiceMate")
    st.caption("Car rental desk · Group 129 · variant V22 · local model")

    probe = Settings.from_env()
    db = open_database(probe.db_path)
    accounts = account_rows(db)
    db.close()

    with st.sidebar:
        st.header("Desk")
        st.page_link("pages/How_to.py", label="How to run, setup and test")
        labels = {
            row["customer_id"]: f"{row['customer_id']} · {row['display_name']} · {row['home_city']}"
            for row in accounts
        }
        customer_id = st.selectbox("Account", list(labels), format_func=lambda key: labels[key])
        chosen = next(row for row in accounts if row["customer_id"] == customer_id)
        st.caption(f"Licence valid until {chosen['license_valid_until']}")
        session_date = st.date_input("Session date", value=date(2026, 12, 10))
        session_name = st.text_input("Session name", value="desk")
        model_id = st.selectbox(
            "Local model",
            [
                "Qwen/Qwen2.5-1.5B-Instruct",
                "microsoft/Phi-3-mini-4k-instruct",
            ],
        )
        st.caption("The first message downloads the weights. Later messages reuse them. CPU replies take a while.")
        date_iso = session_date.isoformat()
        session_id = f"{customer_id}|{date_iso}|{session_name.strip() or 'desk'}"
        st.caption(f"Session `{session_id}`")
        if st.button("Suggestions"):
            st.session_state.show_samples = not st.session_state.get("show_samples", False)

    settings = settings_for(model_id)
    view = snapshot(settings, customer_id, session_id)

    if view["pending"]:
        st.info("A change is waiting. Reply yes or no. Nothing has been written yet.")

    for message in view["messages"]:
        role = message["role"] if message["role"] in {"user", "assistant"} else "assistant"
        with st.chat_message(role):
            st.markdown(message["content"])

    if st.session_state.get("show_samples"):
        for sample in SAMPLES:
            if st.button(sample, key=f"sample-{sample[:24]}"):
                st.session_state.pending_text = sample

    pending_text = st.session_state.pop("pending_text", None)
    typed = st.chat_input("Ask for a car, a price, or a cancellation")
    text = pending_text or typed
    if text:
        with st.chat_message("user"):
            st.markdown(text)
        with st.chat_message("assistant"):
            with st.spinner(f"Running {model_id} locally…"):
                try:
                    result = send(settings, customer_id, session_id, date_iso, text)
                except LLMError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"The model call failed: {exc}")
                else:
                    st.markdown(result["reply"])
                    st.caption(
                        f"{result['orchestrator']} · {result['language']} · "
                        f"{result['prompt_tokens']}+{result['completion_tokens']} tokens · "
                        f"{result['llm_calls']} model calls"
                    )
        st.rerun()

    with st.sidebar:
        st.header("Saved for this account")
        if view["facts"]:
            for fact in view["facts"]:
                st.write(f"{fact['fact_key']}: {fact['fact_value']}")
        else:
            st.write("No saved preferences.")
        st.header("Rentals")
        if view["reservations"]:
            for row in view["reservations"]:
                st.write(
                    f"{row['reservation_id']} · {row['status']} · {row['model_name']} · "
                    f"{row['location']} · {row['pickup_date']} to {row['return_date']}"
                )
        else:
            st.write("No rentals.")
        if view["episodes"]:
            st.header("Past events")
            for summary in view["episodes"][-5:]:
                st.write(summary)


if __name__ == "__main__":
    main()
else:
    main()
