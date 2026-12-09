"""Setup, run, and test notes for the ServiceMate desk."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PYTHON = r"C:\Users\tarun\anaconda3\envs\python312-seml\python.exe"
QWEN_CACHE = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-1.5B-Instruct"

st.set_page_config(page_title="How to run ServiceMate", layout="wide")
st.title("How to run, set up, and test")
st.caption("Group 129 · variant V22 · car rental · local model, no API key")

st.markdown(
    "The desk on the **ServiceMate** page talks to `Qwen/Qwen2.5-1.5B-Instruct` "
    "through Hugging Face `transformers`. Nothing is mocked and no API key is used. "
    "Phi-3 mini is the second model in the sidebar."
)

st.header("Setup")
st.markdown(
    "Use the conda environment `python312-seml` (Python 3.12). "
    "From the project folder:"
)
st.code(
    """conda activate python312-seml
cd C:\\Users\\tarun\\Documents\\mtech\\sem3\\assignment\\convai\\conv-ai-assign1
pip install -r requirements.txt
copy .env.example .env""",
    language="powershell",
)
st.markdown(
    "`requirements.txt` already points pip at the CPU PyTorch wheel. "
    "Leave `SERVICEMATE_LLM=local` in `.env`. Weights download on the first model reply "
    "(about 3 GB for Qwen 1.5B) into the Hugging Face cache."
)

st.header("Run the desk")
st.code(
    f'& "{PYTHON}" -m streamlit run app.py',
    language="powershell",
)
st.markdown(
    "Open the ServiceMate page. Pick an account, keep the session date at **2026-12-10** "
    "unless you are testing another day, and type in the box at the bottom. "
    "A new session name or date starts a fresh conversation. Preferences and rentals stay on the account."
)
st.info(
    "Hours and “what do you remember?” are answered from the database and do not load the model. "
    "A booking, a quote, or a cancellation runs the local model. On CPU that often takes one to three minutes. "
    "The first booking also loads the weights."
)

st.header("Talk to the agent")
st.markdown("Try these on account **CUST1001** (Asha Iyer, Bengaluru), session date **2026-12-10**.")
st.markdown(
    """
| You type | What should happen |
| --- | --- |
| `What are your hours?` | An immediate reply from the ServiceMate car desk. No model call. |
| `Book the cheapest SUV in Bengaluru from 2026-12-20 to 2026-12-22` | The model checks cars, quotes one, and asks you to confirm. The reply says it is not booked yet. |
| `yes` | The reservation is written. The sidebar lists the new rental. |
| `yes` again | No second reservation. |
| `kal se parson tak dilli mein badi gaadi chahiye` | Hindi/Hinglish dates and city are read, then the model asks before booking. |
| `What do you remember about me?` | Saved preferences, or “Preferences: none.” |
"""
)
st.markdown(
    "Reply `yes` or `haan` only after the desk asks. "
    "`CUST1002` has a licence that expired on 2025-06-01, so a booking for that account is refused."
)

st.header("Test from the command line")
st.markdown("One turn, JSON on stdout. This hours check does not load the model:")
st.code(
    f'''& "{PYTHON}" -m servicemate turn --customer CUST1001 --session howto --date 2026-12-10 --text "What are your hours?"''',
    language="powershell",
)
st.markdown("A booking turn loads Qwen and prints `pending: true` until you send `yes` in the same session:")
st.code(
    f'''& "{PYTHON}" -m servicemate turn --customer CUST1001 --session book1 --date 2026-12-10 --text "Book the cheapest SUV in Bengaluru from 2026-12-20 to 2026-12-22"''',
    language="powershell",
)
st.markdown(
    "Reset the sample database with "
    f'`& "{PYTHON}" -m servicemate seed --reset`. '
    "That deletes rentals created during testing and restores the four synthetic accounts."
)

st.header("Where to look")
st.markdown(
    """
- `logs/servicemate.jsonl` — every model call and tool call. `purpose` is `extract` or `react` when the local model ran. `llm_calls` is 0 for hours and recall.
- `data/servicemate.db` — customers, cars, reservations, and saved preferences.
- The sidebar on the desk shows the account’s preferences, rentals, and past events.
"""
)

st.header("Check this machine")
st.markdown("This checks installed libraries and whether Qwen has already been downloaded. It does not load the model.")
if st.button("Check setup"):
    rows = [f"Python {sys.version.split()[0]}"]
    for name in ("torch", "transformers", "streamlit"):
        try:
            module = __import__(name)
            rows.append(f"{name} {getattr(module, '__version__', 'installed')}")
        except Exception as exc:
            rows.append(f"{name} missing ({exc})")
    rows.append("Qwen weights are in the Hugging Face cache." if QWEN_CACHE.exists() else "Qwen weights are not downloaded yet. The first booking will fetch them.")
    for row in rows:
        st.write(row)
