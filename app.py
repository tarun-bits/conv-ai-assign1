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

PLAIN = """
<style>
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stSidebar"] {
  background: #ffffff !important;
  color: #111111 !important;
}
.stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp span, .stApp li, .stApp div {
  color: #111111;
}
[data-testid="stToolbar"], footer, #MainMenu { display: none; }
.block-container { padding-top: 1.2rem; max-width: 880px; }
.stApp h1 { font-size: 1.6rem !important; margin-bottom: 0.4rem; }
.stApp h2, .stApp h3 { font-size: 1.05rem !important; font-weight: 600; margin-bottom: 0.25rem; }
div[data-testid="stVerticalBlockBorderWrapper"] {
  border: 1px solid #222 !important;
  border-radius: 0 !important;
  background: #fff !important;
  min-height: 280px;
}
</style>
"""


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


def snapshot(settings: Settings, session_id: str) -> dict:
    db = open_database(settings.db_path)
    try:
        state = db.load_state(session_id) or {}
        return {
            "messages": db.messages(session_id),
            "pending": bool(state.get("pending_action")),
        }
    finally:
        db.close()


def reset_session(settings: Settings, session_id: str) -> None:
    db = open_database(settings.db_path)
    try:
        db.clear_session(session_id)
    finally:
        db.close()


def main() -> None:
    st.set_page_config(page_title="ServiceMate", layout="centered", initial_sidebar_state="collapsed")
    st.markdown(PLAIN, unsafe_allow_html=True)
    st.title("ServiceMate")

    probe = Settings.from_env()
    db = open_database(probe.db_path)
    accounts = account_rows(db)
    db.close()

    labels = {
        row["customer_id"]: f"{row['customer_id']} {row['display_name']}"
        for row in accounts
    }
    st.subheader("Desk")
    left, right = st.columns(2)
    with left:
        customer_id = st.selectbox("Customer", list(labels), format_func=lambda key: labels[key])
    with right:
        model_id = st.selectbox(
            "Model",
            [
                "Qwen/Qwen2.5-1.5B-Instruct",
                "microsoft/Phi-3-mini-4k-instruct",
            ],
        )
    session_date = date.today()
    date_iso = session_date.isoformat()
    session_id = f"{customer_id}|{date_iso}|desk"
    st.write(f"Session date: {date_iso}")

    settings = settings_for(model_id)
    view = snapshot(settings, session_id)

    st.subheader("Chat")
    with st.container(border=True):
        if view["pending"]:
            st.write("Waiting for yes or no. Nothing has been written yet.")
        if not view["messages"]:
            st.write("No messages yet.")
        for message in view["messages"]:
            who = "You" if message["role"] == "user" else "Desk"
            st.write(f"**{who}:** {message['content']}")

    st.subheader("Your message")
    if st.session_state.pop("_clear_draft", False):
        st.session_state["draft"] = ""
    typed = st.text_input("Message", key="draft", label_visibility="collapsed")
    send_col, reset_col = st.columns(2)
    with send_col:
        send_clicked = st.button("Send", use_container_width=True)
    with reset_col:
        reset_clicked = st.button("Reset session", use_container_width=True)
    if reset_clicked:
        reset_session(settings, session_id)
        st.session_state["_clear_draft"] = True
        st.rerun()
    if send_clicked and typed.strip():
        with st.spinner("Waiting for the model..."):
            try:
                send(settings, customer_id, session_id, date_iso, typed.strip())
            except LLMError as exc:
                st.write(str(exc))
                return
            except Exception as exc:
                st.write(f"The model call failed: {exc}")
                return
        st.session_state["_clear_draft"] = True
        st.rerun()


if __name__ == "__main__":
    main()
else:
    main()
