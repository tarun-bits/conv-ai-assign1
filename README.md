# ServiceMate

Car-rental desk for BITS WILP Conversational AI, group 129, variant V22. The model runs locally. No API key.

## Run and test

On this laptop, use conda `python312-seml` (Python 3.12):

```powershell
conda activate python312-seml
cd C:\Users\tarun\Documents\mtech\sem3\assignment\convai\conv-ai-assign1
pip install -r requirements-cpu.txt
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

Open http://localhost:8501. The first booking downloads Qwen (about 3 GB). A later reply reuses it. On CPU a booking reply can take a minute.

One command-line turn, without the browser:

```powershell
python -m servicemate turn --customer CUST1001 --session demo --date 2026-12-10 --text "What are your hours?"
```

`python -m servicemate seed --reset` restores the four accounts and removes bookings made during testing.

## Test plan and the evaluation log

The 37+ fixed cases are in `eval/cases.py`. `python -m servicemate eval` runs them: each case on a fresh copy of the database, each returning-customer session and each restart in a new Python process on its own date. Every expectation (reply text, pending flag, tools, database end state, memory) is checked.

Quick check with the rule-based fake model (seconds, no download, not a model result):

```bash
python -m pytest -q tests
python -m servicemate eval --llm fake --run-id smoke --log logs/smoke.jsonl
```

Real run for the report (Qwen, on Prayogshala GPU):

```bash
python -m servicemate eval --run-id main --log logs/final.jsonl
python -m servicemate.report_tables --log logs/final.jsonl --lifecycle BOOK-EN
```

Model extraction alone, scored against the hand-written answers in `eval/extract_gold.py` (for comparing prompts, prompting methods, temperature and models):

```bash
python -m servicemate extract-eval --run-id x-v2-fewshot --log logs/final.jsonl
```

The full list of runs for the report is in `submission/HOW_TO_COMPLETE.md`.

Each run appends to the log under its `--run-id`, and `eval/output/summary.json` keeps one summary per run. The log lines `run_start`, `llm`, `tool`, `turn`, `turn_check`, `case_result` and `run_end` carry `run_id`, `case_id` and `turn_no`, so every report number can be traced to the lines it came from. Do not edit the log by hand.

## Prayogshala

In the JupyterLab terminal, from this repo:

```bash
python -m pip install -r requirements-gpu.txt
python -m pip install -r requirements.txt
python -m pip install jupyter-server-proxy
python -m jupyter server extension enable --sys-prefix jupyter_server_proxy
```

The enable line must not say `Validation failed`. Then paste `restart.py` into the terminal. When it prints `Restart scheduled`, that terminal closes. Open JupyterLab again, open a new terminal, and start the app:

```bash
cd /workspace/conv-ai-assign1
python -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
```

In the browser, take the lab URL, remove `/lab`, and add `/proxy/8501/`:

`https://<your-lab-id>-8888.proxy.runpod.net/proxy/8501/`

If `requirements-gpu.txt` fails because the driver is older than CUDA 13.2, install this pair instead, then install `requirements.txt`:

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

## Desk

The page has three parts.

**Desk.** Customer and Model sit side by side. The session date is today’s date on the machine running the app. Changing the customer starts that customer’s chat for today.

**Chat.** A bordered transcript. Lines are **You:** and **Desk:**. While a booking is waiting, the box says nothing has been written yet.

**Your message.** Type here and press Send. Reset session clears this customer’s chat for today. Saved preferences and existing rentals stay on the account.

| Account | Name | Home city | Licence |
| --- | --- | --- | --- |
| CUST1001 | Asha Iyer | Bengaluru | valid through 2028-01-01 |
| CUST1002 | Rohan Das | Delhi | expired 2025-06-01 |
| CUST1003 | Neel Kapoor | Mumbai | valid through 2028-06-01 |
| CUST1004 | Lata Shah | Hyderabad | valid through 2027-12-01 |

The model list is Qwen 1.5B and Phi-3 mini. Qwen is the one to use. Phi-3 needs more memory.

Try these on CUST1001. Reply `yes` or `haan` only after the desk asks. Until then nothing is booked.

| You type | What happens |
| --- | --- |
| `What are your hours?` | Hours, with no model call |
| `Book the cheapest SUV in Bengaluru from 2026-12-20 to 2026-12-22` | A quote, then a request to confirm |
| `yes` | The reservation id. Saying yes again does not book a second car |
| `I need a car from Bangalore. Pickup is tomorrow and return is on 12 Dec` | Dates are read from today. A past year, such as 1 Jan 2025, is refused |
| `kal se parson tak dilli mein badi gaadi chahiye` | Hindi dates and Delhi are read, then the desk asks before booking |
| `What do you remember about me?` | Saved preferences, or none |

CUST1002 cannot book: the licence is expired. Cities served are Bengaluru, Delhi, Mumbai, and Hyderabad.
