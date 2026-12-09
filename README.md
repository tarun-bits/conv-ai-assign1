# ServiceMate

Car-rental desk for BITS WILP Conversational AI, group 129, variant V22. The assistant understands a request, calls tools that read and update SQLite, asks before a booking or cancellation, and remembers the customer. Mixed language (Hinglish and Hindi) is canonicalized in `servicemate/language.py` before the tool call.

The language model runs locally with Hugging Face `transformers`, the same approach as the class Qwen and Phi-3 labs. No API key. Open the app and use the **How to run, setup and test** page for the setup commands, example utterances, and the command-line checks.

Default model: `Qwen/Qwen2.5-1.5B-Instruct`. Second model, for comparison: `microsoft/Phi-3-mini-4k-instruct`.

Group members: to be added.

## Setup

Use the conda environment `python312-seml` (Python 3.12).

```powershell
conda activate python312-seml
cd C:\Users\tarun\Documents\mtech\sem3\assignment\convai\conv-ai-assign1
pip install -r requirements-cpu.txt
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

On a machine with an NVIDIA GPU, install `requirements-gpu.txt` instead of `requirements-cpu.txt`. The model loads on CUDA when that PyTorch build can see the GPU. A `+cpu` wheel cannot.

The first reply downloads the model weights (about 3 GB for Qwen 1.5B, about 7 GB for Phi-3 mini) into the Hugging Face cache. Later replies reuse the loaded weights. On a CPU, a reply can take a minute.

Phi-3 mini is the second choice in the Model dropdown. It needs more RAM than Qwen 1.5B.

## What you can say

- `Book the cheapest SUV in Bengaluru from 2026-12-20 to 2026-12-22`
- `kal se parson tak dilli mein badi gaadi chahiye`
- `What are your hours?`
- `What do you remember about me?`

Reply `yes` or `haan` only after the desk asks. Until then nothing is booked. `CUST1002` has an expired licence, so a booking is refused.

The desk always uses today’s system date as the session date. A new session name starts a new conversation. Preferences and past rentals stay on the account in `data/servicemate.db`. The command line still takes `--date` so a scripted test can name a fixed day.

## Command line

```powershell
python -m servicemate chat --customer CUST1001 --session demo --date 2026-12-10
python -m servicemate turn --customer CUST1001 --session demo --date 2026-12-10 --text "What are your hours?"
```

## How a turn works

1. `servicemate/language.py` canonicalizes Hinglish and Hindi (dates such as `kal`, cities, car class, yes/no).
2. For a booking, quote, cancellation, or multi-part request, the local model returns one JSON object. Code checks the JSON. If it fails, the model is asked once to repair it. Slots the model left empty are filled from the canonicalizer.
3. Hours and “what do you remember?” are answered from code and the database, without a model call.
4. Multi-step work uses the ReAct loop in `servicemate/agent.py`: the model chooses one tool, Python runs it, the result goes back to the model. A failed quote is not repeated with the same car.
5. A booking or cancellation is stored as a pending action until the customer confirms. The tool then writes SQLite. Saying yes again does not create a second row.
6. Preferences are saved only after a yes. Forget deletes the fact from semantic memory, tagged episodic notes, and stored messages.

Prompts live in `prompts/`. `system_v2.txt` is the current system prompt. Extraction and tool choice use temperature 0. A customer-facing paraphrase, when enabled, uses temperature 0.3 and top_p 0.9.

Every model call and tool call is appended to `logs/servicemate.jsonl`. Token counts are the local tokenizer’s counts for that call. Names and phone numbers are stripped from the log.

## Layout

| Path | Role |
| --- | --- |
| `app.py` | Streamlit desk |
| `servicemate/llm.py` | Local model load and generation |
| `servicemate/agent.py` | State, routing, ReAct loop, confirmation |
| `servicemate/language.py` | Mixed-language canonicalizer |
| `servicemate/tools.py` | Availability, quote, book, cancel |
| `servicemate/memory.py` | Short-term transcript, long-term facts, forget |
| `servicemate/db.py` | SQLite schema and synthetic accounts |
| `prompts/` | System, few-shot, and ReAct prompts |
