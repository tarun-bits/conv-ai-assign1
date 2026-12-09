# ServiceMate context (paste or @ this file in another chat)

## What this project is

BITS WILP Conversational AI group assignment (AIMLCZG521). Build **ServiceMate**, a customer-service desk agent that understands a request, calls tools that read or update a database, asks before any change, runs a ReAct loop for multi-step work, and remembers the customer across sessions. A chatbot that only talks, or that describes actions without performing them, does not meet the brief.

This repo is **group 129, variant V22**:

- Domain: **car rental** (check availability, make reservation, cancel reservation).
- Special challenge: **mixed-language customers**. At least 30% of test cases are mixed language (Hinglish). Compare token cost and accuracy against English versions. The challenge must change code, not only the prompt.
- Code already treats this as a code-level canonicalizer in `servicemate/language.py` (Devanagari map, then a Hinglish lexicon for dates, cities, car classes, yes/no, and intent before any tool call). `enabled=False` is the English-only ablation.
- Context budget in `servicemate/config.py` is a team choice (`CONTEXT_BUDGET = 3200`, `REPLY_RESERVE = 500`), not the 3,000-token special challenge. That challenge belongs to other variants.
- Package lives under `servicemate/` (`agent.py`, `llm.py`, `tools.py`, `memory.py`, `policy.py`, `validate.py`, `db.py`, `tokens.py`, `logutil.py`, `cli.py`). Full assignment text: `_assignment_extract.txt`.

How the system is built is up to the team. Marks come from justified choices and results from their own log, not from copying a lab. Frameworks are allowed. If one is used for the ReAct loop or memory, explain how it works and show the team’s own logic.

## What the assignment still requires (do not drop these)

- Tools that actually read or update data. Confirm before a booking or cancellation. No duplicate change on a repeated request. The record must belong to the current customer.
- Own ReAct loop: think → act → observe → repeat, with a stop rule. On a tool error, change the plan. Compare against a simpler baseline on multi-step cases.
- Conversation state kept outside the LLM. Short-term memory: compare two strategies and measure tokens and what each forgets. Long-term memory: store, retrieve, rank; a later session is a fresh process start on its own date; a changed fact replaces the old one; a forgotten fact is removed everywhere it was stored.
- Privacy: ask before saving preferences, answer “what do you remember about me?” truthfully, separate customers, keep personal details out of the log.
- Prompt in its own file, improved at least once with numbers. Structured output. At least two prompting approaches, with metrics, reported separately for missing details and multi-ask turns. Check format and business rules in code, with a recovery strategy. Generation settings chosen from evidence.
- At least 30 fixed test cases: missing details, more than one ask, out of scope, multi-step with expected data end state, business-rule refusals, a returning customer across at least three sessions on different dates (changed facts, forget, important past events). For V22, at least 30% mixed language, plus the English comparison.
- Log every LLM call and tool call. Report numbers must come from that log.
- One own improvement beyond the brief, with its effect shown.

## Reference notebooks: what to reuse

These labs are the same course. They are techniques, not a ServiceMate skeleton. Do not submit them as the project. Do not rebuild their demos inside the agent.

### Use as the prompting pattern

`ref/2_Prompt_Engineering.ipynb` — Chapter 6 of *Hands-On Large Language Models* (Phi-3 mini). Maps to Task 2.

Reuse:

- A written instruction / chat roles as the system prompt (own file, Task 2a).
- Temperature and `top_p` by turn type (Task 2d). Low temperature for JSON extraction and tool decisions. Slightly higher only for the customer-facing reply. The code already sketches this in `config.GENERATION` (`extract`/`react`/`repair`/`summarize` at 0.0, `respond` at 0.3).
- Compare at least two of: zero-shot JSON, few-shot JSON, chain-of-thought. Chain-of-thought belongs on the think step of multi-step requests, not on every turn. Default prompting in config is `fewshot`.
- A fixed JSON shape for “what this turn means,” then a code check that the output really matches it before any tool runs (Task 2b, 2c).

Leave out the joke, summary, and RPG examples. Do not make Phi-3 mandatory. Any hosted or local model is allowed. Compare at least two models on quality, speed, and cost (Task 5). Config prices `gpt-4o-mini` and `gpt-4.1-mini` only as illustrative rates; replace with the models actually called.

### Use only for long-term memory retrieval

`ref/Similarity  Hybrid implementation.ipynb` — cosine similarity, BM25, reciprocal rank fusion, optional cross-encoder rerank. Maps to Task 4c (retrieve and rank) and, if the prompt is over budget, Task 4e (what to keep).

A small rental database does not need the full four-stage stack as the only design. Prefer:

- Exact match on customer id, booking id, city, car class, and dates.
- Embedding similarity for preferences and past requests worded differently (including Hinglish after canonicalization).
- Compare that ranker with a simpler one (for example most-recent facts first) and report which facts each one drops.

Config already has `memory_ranker = "relevance"` and `budget_strategy = "drop_history_first"`. If a cross-encoder is added, treat it as the extra improvement (Task 6) and measure it. Do not turn ServiceMate into a document search demo.

### Use only to count tokens

`ref/Handson2-byte_pair_encoding (1).ipynb` — toy BPE, then a Hugging Face BPE tokenizer. Session 1 and Tasks 4b/4e need token counts (short-term memory comparison, context budget, and for V22 the English vs mixed-language token-cost comparison).

Count with the tokenizer of the model that is actually called (`servicemate/tokens.py`). Do not reimplement BPE inside ServiceMate. A custom tokenizer does not satisfy any task.

### Optional, not the core design

`ref/APO_GEPA_DSPy_Conversational_AI_Virtual_Lab.ipynb` — DSPy signature plus GEPA automatic prompt optimization on a 5-way intent classifier (`billing`, `technical`, `account`, `cancellation`, `general`). No tools, ReAct, database, or memory.

Relevant only as a method for Task 2a (improve the prompt and show the accuracy change) or as the Task 6 extra improvement, if GEPA is run on ServiceMate’s own prompt and scored on the fixed car-rental test set. It is not an implementation of this assignment. The lab’s intent labels are not this domain.

## Pattern to keep

1. System prompt in `prompts/`, JSON extraction of the turn, few-shot vs another approach, temperature by turn type, code validation and repair before tools.
2. Tools mutate the car-rental database only after confirmation. ReAct for dependent steps (check availability → book → confirm). A simpler baseline for the comparison.
3. State outside the model. Two short-term strategies. Long-term facts retrieved by exact keys plus similarity, compared with one simpler ranker. Forget deletes every copy. Mixed language is handled in `language.py` before the tool call, and English vs Hinglish is compared on accuracy and tokens.
4. Every number in the report comes from the unedited log.

## Do not do

- Do not replace the agent with any of the ref notebooks.
- Do not add a from-scratch BPE tokenizer.
- Do not treat the 3,000-token window, shared family account, unreliable backend, or changing-rules challenges as this variant. This variant is mixed language.
- Do not claim a booking succeeded unless the tool wrote it.
