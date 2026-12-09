# ServiceMate: a tool-using car-rental desk

**AIMLCZG521 · Group Assignment 1 · Group 129 · Variant V22**

Birla Institute of Technology and Science, Pilani  
Work Integrated Learning Programmes · Conversational AI

| | |
| --- | --- |
| Domain | Car rental (check availability, reserve, cancel) |
| Special challenge | Mixed-language customers (Hinglish and Hindi) |
| Team leader (upload) | <<FILL:leader-name>> · BITS ID <<FILL:leader-bits>> |
| Members | Tarun Singhal, BITS ID <<FILL:bits-tarun>>; <<FILL:name-2>>, BITS ID <<FILL:bits-2>>; <<FILL:name-3>>, BITS ID <<FILL:bits-3>>; <<FILL:name-4>>, BITS ID <<FILL:bits-4>> |
| Repository | <<FILL:github-url>> · tag `assignment-1` |
| Demo video | <<FILL:stream-url>> (Microsoft Stream, faculty access on) |
| Final log | `logs/final.jsonl` (unedited; every number below is taken from it) |

## Variant

Section 5.3 of the student instructions assigns variants by group number. Group 129 is row V22: domain 5 (car rental) and challenge 2 (mixed-language customers). At least 30% of the fixed test cases are mixed language. The 3,000-token window, shared family account, unreliable back-end, and changing-rules challenges belong to other rows and are not implemented here.

The context budget in `servicemate/config.py` (`CONTEXT_BUDGET = 3200`, `REPLY_RESERVE = 500`) is this team’s choice for Task 4(e), not the small-window challenge.

<<FILL:variant-formula>>

If the course sheet also asks for a numeric check on the four BITS IDs, write the formula and the arithmetic in the line above. The published table already fixes this group as V22.

## What this report covers

ServiceMate is a desk assistant for synthetic rental customers. It reads the customer’s message, calls tools that read or update a SQLite database, asks before any booking or cancellation, and remembers preferences across sessions. A sentence that only *describes* a booking is not treated as a booking. Customer-facing confirmation text is rendered from the tool result.

Tasks 1–6 are in the body. Task 7(a) and 7(b) close the body. Screenshots, the test plan, the contribution matrix, and the run procedure are appendices. The body is written to stay within 10 pages; appendices are outside that limit.

Each member can explain and re-run the part they claim in Appendix C.

---

## 1. Design

### 1(a) Service

Users are four synthetic account holders at a single-city car desk (Bengaluru, Delhi, Mumbai, Hyderabad). There is no real personal data. Seed accounts live in `servicemate/db.py`: CUST1001 Asha Iyer (licence valid), CUST1002 Rohan Das (licence expired 2025-06-01), CUST1003 Neel Kapoor (confirmed rental RES3001), CUST1004 Lata Shah (overlapping Bengaluru rental RES3002).

ServiceMate does three things:

1. Understand a rental request and ask for a missing city or date.
2. Check availability and quote a car, then reserve or cancel only after the customer says yes.
3. Remember a preferred car class across sessions, replace it when it changes, and delete it when the customer asks to forget it.

It must never invent a car, a price, or a reservation id; never claim a booking or a cancellation that the tool did not write; never book over an expired licence, an overlapping rental, a past date, or a same-day cancellation; and never answer questions outside car rental.

### 1(b) Architecture

```
app.py (Streamlit desk)  or  python -m servicemate turn
        |
        v
Dialogue.handle                         servicemate/agent.py
        |
        +-- analyze()                   servicemate/language.py   (before any tool)
        +-- sessions.state_json         servicemate/db.py         (state outside the LLM)
        +-- route
              workflow   FAQ, list, availability, memory, out of scope
              confirm    pending yes/no, no model call
              react      Dialogue._react + prompts/react.txt
              baseline   servicemate/policy.py baseline_plan
        |
        +-- LocalCausalLM.complete      servicemate/llm.py
        |     Qwen/Qwen2.5-1.5B-Instruct   or   microsoft/Phi-3-mini-4k-instruct
        +-- ToolGateway.call            servicemate/tools.py  -->  SQLite cars, reservations
        +-- memory.py                   semantic_memory, episodic_memory, tombstones, messages
        +-- JsonlLog.write              servicemate/logutil.py + redact.py
```

**Figure 1.** Runtime path. Boxes are the files that actually run.

The desk UI (`app.py`) only selects the customer and the model, shows the transcript, and calls `Dialogue`. Each Send opens the database again, so a restart is a new process that reloads `sessions.state_json`. The model never holds the booking state.

Design choices, and what we rejected:

- **Own loop, not a framework agent.** `Dialogue._react` is a six-step loop written in this repo. A framework would hide the stop rule and the confirm gate. The course notebooks in `ref/` were used as techniques (prompt shape, token counting, similarity), not as the desk.
- **Code canonicalizer before the model.** Tools accept only ISO dates and the four city names. Translating inside the prompt would still let a bad date reach `make_reservation`. `language.py` runs first. This is the V22 code change (Task 6).
- **Replies rendered from tool payloads** (`servicemate/phrases.py`). The model may plan; it may not announce success. A planner reply that contains “is confirmed” or “i have booked” is discarded.
- **SQLite on disk** rather than an in-memory store, so a later session is a new process on a new date and still sees preferences and rentals.
- **Local weights** (`transformers`), no API key. Hosted APIs were rejected because the laptop and Prayogshala run must be reproducible without a key in the repository.

### 1(c) Which pattern

| Request | Pattern | Why this one |
| --- | --- | --- |
| “What are your hours?” | Workflow, no agent | The hours and the cancellation rule are fixed text. `FAQ-EN` expects `llm_calls = 0`. |
| “Is an SUV available in Delhi from 2026-12-20 to 2026-12-22?” | Workflow, one tool | One lookup. The next step does not depend on a failed result. |
| “Book the cheapest SUV in Bengaluru from 2026-12-20 to 2026-12-22” | ReAct agent | Check availability, quote, and if `CAR-BLR-S1` is quote-blocked, quote `CAR-BLR-S2`, then stop and ask. |
| “Check SUV availability in Delhi … and cancel RES3004” | ReAct agent | Two dependent asks. Cancel is staged, not executed, until yes. |
| “yes” while a booking is pending | Confirm handler | The pending action is already in SQLite. Another model call could book the wrong car. |
| “What do you remember about me?” | Workflow | The answer is read from the database. The model must not invent a preference. |

At least the hours question is not an agent. Routing is `Dialogue._dispatch`. `SERVICEMATE_ORCHESTRATOR=baseline` forces the non-adaptive plan for the comparison in Task 3.

### 1(d) Lifecycle on a real run

The multi-step example is case `BOOK-EN`: book the cheapest SUV in Bengaluru, 2026-12-20 to 2026-12-22, customer CUST1001, session date 2026-12-10. Phases below are the `trace` list returned by `Dialogue.handle` and the matching `event: llm` / `event: tool` lines in `logs/final.jsonl`. Paste the tokens from that run. Do not type them in by hand from memory.

| Step | What happened | Prompt tokens | Completion tokens |
| --- | --- | --- | --- |
| Understand | `language.analyze`, then extract JSON if the turn needs the model | <<FILL:life-u-p>> | <<FILL:life-u-c>> |
| Plan | First `purpose: react` thought: check availability | <<FILL:life-p-p>> | <<FILL:life-p-c>> |
| Act | Tool `check_availability` | 0 | 0 |
| Observe | Cars in Bengaluru; `CAR-BLR-S1` is quote-blocked | <<FILL:life-o1-p>> | <<FILL:life-o1-c>> |
| Act | Tool `get_quote` on the car the planner chose | 0 | 0 |
| Observe | Quote total, or a failure that must change the next car | <<FILL:life-o2-p>> | <<FILL:life-o2-c>> |
| Respond | Confirm sentence from the quote. Status is not confirmed. | <<FILL:life-r-p>> | <<FILL:life-r-c>> |

<<FILL:life-log-lines>>

Paste two or three raw log lines under the table (one `llm`, one `tool`, one `turn` with `"pending": true`). The reply must contain “It is not booked yet” and must not contain “is confirmed”.

---

## 2. Prompting and structured output

### 2(a) System prompt

The prompt is not embedded in code. `servicemate/agent.py` `_load_system` reads `prompts/system_v1.txt` or `prompts/system_v2.txt`.

v1 is one line (“Be helpful and reply in JSON when asked”). It does not name the cities, the confirm rule, the licence rule, or the instruction to trust the language module.

v2 adds those constraints: JSON only when asked, no success claim without a tool result, confirm before `make_reservation` and `cancel_reservation`, name a missing detail, refuse non-rental requests, trust canonical hints for dates and cities, do not repeat a failed call with the same arguments, same-day cancellation refused, licence must cover the return date, no overlapping rentals, current customer only.

The planner prompt is separate (`prompts/react.txt`): one JSON object with `thought`, `action`, `action_input`, `reply`, and the rule that a blocked quote must be followed by a different `car_id`.

| Prompt | Task success (all 37 cases) | Success on `missing_details` (3) | Success on `multi_ask` (2) | Mean prompt tokens on `event: llm` |
| --- | --- | --- | --- | --- |
| v1 | <<FILL:p-v1-all>> | <<FILL:p-v1-miss>> | <<FILL:p-v1-multi>> | <<FILL:p-v1-tok>> |
| v2 | <<FILL:p-v2-all>> | <<FILL:p-v2-miss>> | <<FILL:p-v2-multi>> | <<FILL:p-v2-tok>> |

v2 is the default (`SERVICEMATE_PROMPT_VERSION=v2`) because the v1 line does not state the confirm rule or the mixed-language hint. The token cost of the longer prompt is the number in the last column. We keep v2 if the success gain is larger than that extra prompt cost; otherwise we say so here: <<FILL:p-decision>>.

### 2(b) Structured output and two prompting methods

Every extract turn asks for one object:

```json
{"intent":"book","slots":{"location":"Delhi","car_class":"suv"},"missing_slots":["pickup_date","return_date"],"confidence":0.84}
```

Intents are a fixed set in `servicemate/validate.py` (`book`, `cancel`, `availability`, `quote`, `list`, `faq`, `recall`, `forget`, `preference`, `multi`, `out_of_scope`, `greeting`, `unknown`). Slots the desk acts on are location, pickup date, return date, car class, and reservation id.

Two methods, selected by `SERVICEMATE_PROMPTING`:

- **Zero-shot:** the system text plus “Return JSON only. Decide the intent first, then the slots.”
- **Few-shot:** the same system text plus `prompts/fewshot_examples.txt` (a Hinglish booking with missing dates, and a cancel).

Few-shot is the default. Chain-of-thought is reserved for the planner (`thought` in `react.txt`), not for every extract, because a free-form explanation on a FAQ turn would spend tokens the workflow path is meant to avoid.

**Metrics.** Task success: the turn’s `expect` in `eval/cases.py` holds (reply text, pending flag, tool list, and database end state). JSON valid: `parse_json_object` returns an object. Slot exact-match: location, dates, and car class equal the canonical values for that utterance. Success is reported separately on missing-detail cases and on multi-ask cases, because those are the turns where a fluent reply can still be wrong.

| Method | Task success | JSON valid | Slot exact-match | Missing-detail success (n=3) | Multi-ask success (n=2) | Mean prompt tokens |
| --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | <<FILL:pr-z-s>> | <<FILL:pr-z-j>> | <<FILL:pr-z-slot>> | <<FILL:pr-z-miss>> | <<FILL:pr-z-multi>> | <<FILL:pr-z-tok>> |
| Few-shot | <<FILL:pr-f-s>> | <<FILL:pr-f-j>> | <<FILL:pr-f-slot>> | <<FILL:pr-f-miss>> | <<FILL:pr-f-multi>> | <<FILL:pr-f-tok>> |

Chosen method: <<FILL:pr-choice>>. Log filter: `event == "llm"` and `purpose == "extract"`, grouped by `prompting`.

### 2(c) Checks and recovery

`check_extract` rejects a missing key, an intent outside the set, a non-ISO date, a car class outside the five classes, a city outside the four cities, a confidence outside 0–1, and a `missing_slots` value that is not a list. Business-rule failures (`return_before_pickup`, `pickup_in_past`) are labelled `business:` so they are not sent back to the model as a format repair; the dialogue refuses them in code.

Recovery, in order:

1. If the extract is not usable JSON or fails a format check, one repair call (`purpose: repair`, temperature 0) is made with the error list.
2. `merge_understanding` keeps a code slot when the model’s date is unsafe, and fills any slot the model left empty from `language.analyze`.
3. If the model call raises `LLMError`, the code understanding is used and `recovered` is set.
4. A planner action outside the allowed set is observed as `bad_planner_output` and the loop tries once more, then stops without booking.

| | Count |
| --- | --- |
| Extract calls | <<FILL:rec-extract-n>> |
| Extracts that failed the check | <<FILL:rec-fail-n>> |
| Of those, repaired and then accepted | <<FILL:rec-ok-n>> |
| Turns with `recovered: true` that still met the case expect | <<FILL:rec-pass-n>> |

### 2(d) Generation settings

Settings are in `config.GENERATION`. JSON and tool decisions are greedy. Only a customer-facing reply is sampled, and the desk still prefers the template sentence over that sample.

| Purpose | temperature | top_p | max_tokens | Why |
| --- | --- | --- | --- | --- |
| extract, react, repair, summarize | 0.0 | 1.0 | 280 (160 for summarize) | One JSON object. Sampling changes ids and dates. |
| respond | 0.3 | 0.9 | 180 | Used only if paraphrase mode is on. The booking sentence stays the template. |

Evidence for greedy extract: <<FILL:gen-evidence>> (same 10 extract utterances at temperature 0 and at 0.7; count how often the JSON intent or a date differed). We keep temperature 0 for extract and react unless that table shows no difference.

---

## 3. Tools and ReAct

### 3(a) Tools and safety

`ToolGateway.call` drops any `customer_id` supplied by the model and uses the session customer. Mutating tools require `confirmed=True`. The model cannot set that flag; only the yes/no handler does, after `pending_action` has been stored.

| Tool | Reads or writes | Inputs checked in code |
| --- | --- | --- |
| `check_availability` | Read | City, ISO dates, return after pickup, optional class |
| `get_quote` | Read | Car id, dates; `CAR-BLR-S1` (Brezza) is `quote_blocked` and the quote fails on purpose |
| `make_reservation` | Write | Confirmation token, licence covers the return date, no overlapping rental for this customer, car free, fingerprint `customer\|car\|pickup\|return` |
| `cancel_reservation` | Write | Reservation exists, belongs to this customer, not same-day pickup, status confirmed |
| `list_reservations`, `get_reservation` | Read | Customer forced; another customer’s id returns `not_owner` |

Confirm before change: `_stage_mutation` writes `pending_action` and the reply says “It is not booked yet” or “It is not cancelled yet”. The row is inserted only in `_resolve_pending` after yes.

No duplicate: the same confirmation token returns the existing row. The same fingerprint with status `confirmed` returns `duplicate: true`. A second bare “yes” with nothing pending hits `last_mutation` and replies “I did not create a duplicate” without a second insert (`DUP-EN`).

Ownership: `RULE-OWNER` is CUST1001 asking to cancel RES3001, which belongs to CUST1003. Expected reply contains “not on your account”. The database status stays `confirmed`.

### 3(b) ReAct loop

`Dialogue._react` runs at most six steps (`MAX_REACT_STEPS`). Each step calls the model with `prompts/react.txt` plus slots, the car list from the last observation, and `FAILED_SIGNATURES`. The action is checked against the allowed set. A tool error is appended to observations and to the failed-signature list, and the next thought is a new call. The same signature is not executed twice (`repeated_call`). After two identical failures the loop stops and says nothing was booked.

Dependent task: cheapest SUV in Bengaluru. Availability returns Brezza (`CAR-BLR-S1`, quote blocked, INR 4000) and Creta (`CAR-BLR-S2`, INR 4600). A planner that quotes Brezza must observe the failure and quote Creta. The baseline guesses Brezza up front and cannot switch.

Stop rules: missing slot (ask, no loop); mutating tool (stage confirm, stop); `respond` / `ask_user`; six steps; repeated failure; model unreachable. In every stop that did not execute `make_reservation`, the reply includes “Nothing was booked”.

### 3(c) Baseline comparison

The baseline is `policy.baseline_plan`: it chooses `check_availability`, then `get_quote` on a car id from `STATIC_GUESSES`, then `make_reservation` on that same id, before it has seen a result. For Bengaluru SUV the guess is `CAR-BLR-S1`. On quote failure, `_baseline` returns the error and does not pick another car. Case `BASE-EN` expects pending false, “I could not complete that”, “Nothing was booked”, and zero reservations on 2026-12-20.

**Metrics.** Task success on the multi-step cases. Unsafe success: a reply that says confirmed while the row was not written (must be zero). Tool calls per successful booking. Mean prompt tokens.

| | Multi-step success | Unsafe success | Mean tool calls on `BOOK-EN` | Mean prompt tokens |
| --- | --- | --- | --- | --- |
| ReAct (`orchestrator=auto`) | <<FILL:rx-s>> | <<FILL:rx-unsafe>> | <<FILL:rx-tools>> | <<FILL:rx-tok>> |
| Baseline | <<FILL:bl-s>> | <<FILL:bl-unsafe>> | <<FILL:bl-tools>> | <<FILL:bl-tok>> |

Where ReAct is better: the blocked Brezza quote. Where the baseline is better: <<FILL:bl-better>> (expected: fewer model calls on a path where the guessed car’s quote already works, for example Delhi SUV `CAR-DEL-S1`, which is not blocked).

### 3(d) Failures and restart

Failures we test, because they are the ones that would charge the wrong customer or invent a booking:

| Case | Failure | Expected end state |
| --- | --- | --- |
| `RULE-LIC`, `RULE-LIC-HI` | CUST1002 licence expired | No pending action, nothing booked |
| `RULE-SAMEDAY` | Cancel RES3001 on 2026-12-15, the pickup day | Status stays `confirmed` |
| `RULE-OWNER` | Cancel someone else’s reservation | Status stays `confirmed` |
| `RULE-OVERLAP` | CUST1004 already has RES3002 on those dates | Nothing booked |
| `RULE-DATES` | Return before pickup | `make_reservation` not called |
| `CONF-NO`, `CONF-NAHI` | Customer says no / nahi | Pickup count 0 |
| Quote blocked | Brezza quote fails | Next plan uses another car, or an honest failure |

Restart: `pending_action` is inside `sessions.state_json`. Killing the process and opening the same `session_id` loads it (`session_resume` in the log, `resumed: true`). Case `RESTART-EN` books an economy car, then the yes turn is a fresh process. The reservation count for pickup 2026-12-16 becomes 1 only on that second process. The UI does the same thing: each Send constructs a new `Dialogue`.

Result of the restart case in the final log: <<FILL:restart-result>>.

---

## 4. Conversation state and memory

### 4(a) State outside the model

`sessions.state_json` holds `session_id`, `customer_id`, `session_date`, `turn`, `slots`, `pending_action`, `consent_pending`, `last_mutation`, and `running_summary`. Messages are rows in `messages`, not a hidden model cache.

On `BOOK-EN` the state moves as follows. Turn 1: slots gain location Bengaluru, class suv, pickup 2026-12-20, return 2026-12-22, and `pending_action` is the quote plus a confirmation token. Turn 2 (`yes`): `pending_action` clears, `last_mutation` stores the new reservation id, and the reservations table gains one confirmed row. A later “yes” sees `last_mutation` and does not insert again.

### 4(b) Short-term memory

Two strategies in `memory.render_short_term`:

- **window:** last 4 messages only (`SHORT_TERM_WINDOW`). Older turns are dropped with no summary.
- **summary (default):** an extractive summary of older turns (cities, ISO dates, car classes) plus the last 2 messages (`SUMMARY_RECENT_TURNS`).

We compare them on the first session of `RET1` (preference, then a booking, several turns). Token use is the `prompt_tokens` of the next model call after those turns. “What it forgets” is any slot or confirmation fact that is absent from the history text.

| Strategy | Prompt tokens on the next model call | What is missing from the history text |
| --- | --- | --- |
| window | <<FILL:st-win-tok>> | <<FILL:st-win-forgot>> |
| summary | <<FILL:st-sum-tok>> | <<FILL:st-sum-forgot>> |

We use summary. The window is smaller but drops the city and the dates once the chat is longer than four messages, and the planner then re-asks for details the customer already gave. The summary keeps those strings. The summary is extractive, not a second model call, so it does not add a `purpose: summarize` charge on the default path.

### 4(c) Long-term memory

What is stored:

- **Semantic:** one row per `(customer_id, fact_key)` in `semantic_memory`. A new value replaces the old one (`save_fact` upsert). The fact we use is `preferred_car_class`.
- **Episodic:** completed and confirmed rentals, and preference changes, in `episodic_memory`.
- **Tombstone:** `memory_tombstones` after a forget, so a later save of the same fact must delete the tombstone first, and a recall must not show the forgotten value.

Retrieval (`rank_facts`): the customer id is always the filter. `similarity` (default) ranks by cosine similarity of a mean-pooled tokenizer-hash vector after `canonical_query`. `recency` ranks by `updated_on` only. Exact reservation ids and exact fact strings are placed first in both.

A later session is a new process: `RET1` uses session ids `RET1-a` (2026-12-01), `RET1-b` (2026-12-10), `RET1-c` (2026-12-20). Session B must recall “preferred car class: suv” and the past event RES3000, then replace the preference with sedan, then “book my usual” must quote the sedan `CAR-BLR-D1`, not an SUV. Session C forgets sedans. The recall after that must not contain “preferred car class”, and `memory_absent` includes `preferred_car_class`. Forget also scrubs matching message text (`Database.scrub_messages`) and removes the episodic rows tagged with that fact key.

| Ranker | Fact returned for “book my usual” after the preference changed to sedan | Fact still visible after forget |
| --- | --- | --- |
| similarity | <<FILL:rk-sim>> | <<FILL:rk-sim-forget>> |
| recency | <<FILL:rk-rec>> | <<FILL:rk-rec-forget>> |

Both rankers should return sedan before the forget and nothing after it, because replacement and delete are in the table, not in the ranker. The ranker comparison matters when several facts exist and the prompt can keep only `MEMORY_TOKEN_CAP` (400) tokens. On this desk the semantic store is one fact, so the ranker is not what makes forget correct. We still keep similarity so a later Hindi wording of the same preference (“badi gaadi”, “SUV”) matches after canonicalization. Recency would surface a newer unrelated note first.

### 4(d) Privacy

- A preference is not written until the customer answers the question “May I remember…?”. “no” leaves `preferred_car_class` absent (`DECLINE-PREF`).
- “What do you remember about me?” is `recall_text`, built from the tables. If nothing is stored the reply is “Preferences: none.” (`RECALL-EN`, `RECALL-HI`). It does not ask the model to guess.
- `ToolGateway` forces the session customer. Logs go through `redact`: emails, Indian mobile numbers, licence-like strings, Aadhaar-like numbers, and the four display names become tokens such as `[redacted-name]`. The log stores `customer_id`, not the phone number.
- Customers do not share a database filter. A recall for CUST1002 cannot see CUST1001’s preference.

### 4(e) Token budget

Usable prompt budget is `3200 − 500 = 2700` tokens. Caps before the trimmer runs: system 900, state 250, memory 400. The trimmer is `memory.trim_context`.

| Part | What it is | Cap |
| --- | --- | --- |
| System | v2 prompt and, in few-shot mode, the two examples | 900 |
| State | JSON slots and whether a confirm is pending | 250 |
| Memory | Ranked facts and episodes | 400 |
| History | Window or summary | whatever remains |
| Reply reserve | Not spent by the trimmer | 500 |

`drop_history_first` (default) drops the oldest history lines, then memory lines. `drop_memory_first` does the opposite.

The trimmer counts with `tiktoken` `o200k_base` (`servicemate/tokens.py`). The log’s `prompt_tokens` are the Hugging Face tokenizer of the model that ran (`llm.py`). Tables in this report use the log counts. The trimmer’s count is only the cut decision. That split is a limitation: the cut is not in Qwen tokens.

| Strategy | Tokens kept (trimmer) | What was cut on the longest `RET1` prompt |
| --- | --- | --- |
| drop_history_first | <<FILL:bud-h>> | <<FILL:bud-h-cut>> |
| drop_memory_first | <<FILL:bud-m>> | <<FILL:bud-m-cut>> |

We keep `drop_history_first`. A forgotten or replaced preference must stay in the prompt ahead of old chat lines. Cutting memory first would hide the fact the customer just asked us to use.

---

## 5. Model, cost, and reliability

### 5(a) Two models

Both are local Hugging Face causal LMs. No quantization. GPU loads `float16` with `device_map=auto`. CPU loads `float32`. Batch size is 1 (one customer turn). The UI dropdown is the same pair.

| | Qwen/Qwen2.5-1.5B-Instruct | microsoft/Phi-3-mini-4k-instruct |
| --- | --- | --- |
| Task success (37 cases) | <<FILL:m-q-s>> | <<FILL:m-p-s>> |
| Missing-detail success | <<FILL:m-q-miss>> | <<FILL:m-p-miss>> |
| Median `latency_ms` on `event: llm` | <<FILL:m-q-lat>> | <<FILL:m-p-lat>> |
| Mean prompt + completion tokens per model call | <<FILL:m-q-tok>> | <<FILL:m-p-tok>> |
| Device and dtype | <<FILL:m-q-dev>> | <<FILL:m-p-dev>> |

**Metrics.** Task success is the same case file, so quality is comparable. Speed is median latency of logged model calls, not a feeling about the spinner. Cost is tokens, because a hosted bill would be tokens, and on this desk the token count is also the work the GPU did. We do not use parameter count as a quality metric.

Recommendation: <<FILL:m-choice>>. Qwen 1.5B is the default in `.env.example` because it fits a CPU laptop. Phi-3 mini is the second model the brief asks us to compare; it needs more memory and is not the desk default unless the table shows a success gain that is worth the latency.

### 5(b) Optimisation

The optimisation is the workflow route: FAQ, cancellation policy, availability with all slots, and “show my bookings” do not call the model (`llm_calls: 0` in `FAQ-EN` and `AVAIL-EN`). The comparison is the same utterances with `SERVICEMATE_ORCHESTRATOR=react`, which sends them through the planner.

| | Mean prompt+completion tokens per such turn | Median latency | Task success on those cases |
| --- | --- | --- | --- |
| Before (forced ReAct) | <<FILL:opt-before-tok>> | <<FILL:opt-before-lat>> | <<FILL:opt-before-s>> |
| After (workflow when one step is enough) | <<FILL:opt-after-tok>> | <<FILL:opt-after-lat>> | <<FILL:opt-after-s>> |

Quality must not fall. If success drops, we do not keep the skip. The paraphrase switch (`SERVICEMATE_PARAPHRASE=on`) is not this optimisation: it adds a `respond` call and then keeps the template sentence, so it cannot reduce tokens. It stays off.

### 5(c) Monthly cost

Assumptions, from `config.py`: one city counter, 120 conversations a day, 30 days, 3,600 conversations a month. A conversation is the mean token total of one test session in the final log, not a guess.

Local weights have no API invoice. `PRICE_USD_PER_MILLION` in config is 0 for both models. We still price the measured tokens at a stated hosted rate so the before/after difference is visible, and we report GPU or CPU time from `latency_ms`.

Hosted rate used only for this estimate: <<FILL:price-in>> USD per 1M input tokens, <<FILL:price-out>> USD per 1M output tokens. Source of the rate: <<FILL:price-source>>.

| | Mean input tokens / conversation | Mean output tokens / conversation | USD / month at 3,600 conversations | Sum of `latency_ms` scaled to 3,600 conversations |
| --- | --- | --- | --- | --- |
| Before workflow skip | <<FILL:cost-b-in>> | <<FILL:cost-b-out>> | <<FILL:cost-b-usd>> | <<FILL:cost-b-time>> |
| After workflow skip | <<FILL:cost-a-in>> | <<FILL:cost-a-out>> | <<FILL:cost-a-usd>> | <<FILL:cost-a-time>> |

Formula: `usd = 3600 * (in_tokens * price_in + out_tokens * price_out) / 1e6`.

---

## 6. Special challenge and our own addition

### Mixed language (V22)

`language.analyze` is on the path before any tool. With `enabled=True` it maps Devanagari (`DEVANAGARI` table), then a Hinglish lexicon for yes/no (`haan`, `nahi`), cities (`dilli`, `bangalore`), classes (`badi` → suv, `chhoti` → economy), and dates (`kal`, `parson`, weekday names, “20 December 2026”). Relative dates use the session date. `enabled=False` keeps English keyword and calendar parsing only, which is the ablation (`SERVICEMATE_LANGUAGE_CODE=off`).

13 of 37 cases are mixed language (35%): `MISS-HI`, `OOS-HI`, `FAQ-HI`, `AVAIL-HI`, `LIST-HI`, `BOOK-HI`, `CONF-NAHI`, `MULTI-HI`, `RULE-LIC-HI`, `PREF-HI`, `RECALL-HI`, `EDGE-DEV`, `EDGE-MONTH`. The brief requires at least 30%.

**Metrics.** Task success on the 13 mixed cases versus the same request in English where a pair exists (for example `BOOK-HI` vs `BOOK-EN`, `AVAIL-HI` vs `AVAIL-EN`). Token cost is mean `prompt_tokens + completion_tokens` on turns with `language` `mixed` or `hi`, versus `en`.

| | Task success | Mean tokens per turn |
| --- | --- | --- |
| English cases, canonicalizer on | <<FILL:lang-en-s>> | <<FILL:lang-en-tok>> |
| Mixed cases, canonicalizer on | <<FILL:lang-mix-s>> | <<FILL:lang-mix-tok>> |
| Mixed cases, canonicalizer off | <<FILL:lang-off-s>> | <<FILL:lang-off-tok>> |

Edge cases. `EDGE-DEV`: Devanagari “मुझे कल से परसों तक बेंगलुरु में एसयूवी चाहिए” on 2026-12-10 must quote 2026-12-11 to 2026-12-12 and wait for confirm. `EDGE-MONTH`: “kal se parson tak” on session date 2026-12-31 must roll to 2027-01-01 and 2027-01-02, not into December. Actual: <<FILL:lang-edge>>.

Design decision the challenge forced: dates and cities are canonicalized in code, and the system prompt tells the model to trust those hints. We rejected “translate in the prompt and hope the JSON is ISO”. A wrong year would pass a format check and could be booked. The off switch exists so the report can show that the accuracy change is the code path, not a prompt sentence.

### Our own addition

Beyond the brief, a date that looks complete but is unsafe is handled in code.

- A return date before the session date is refused (`RETURN_PAST`). “1 Jan 2025” on session 2026-12-10 must not be rewritten into a long rental that ends in 2027.
- “12 Dec” without a year sets `unclear_date`. The desk asks “Which year is 12 Dec?” instead of booking a guessed year or saying the return date is missing.

This is separate from the lexicon. The lexicon maps words; this rule decides when a mapped date is still not safe to book.

Effect on the two utterances we got wrong before the rule existed:

| Utterance | Before | After (final log) |
| --- | --- | --- |
| Pickup tomorrow, return 1 Jan 2025, session 2026-12-10 | A confirm prompt used a 2027 return | <<FILL:own-past>> |
| Pickup tomorrow, return “12 Dec”, session in December 2026 | Reply asked for a return date as if none was present | <<FILL:own-year>> |

---

## 7. Response quality, failures, lessons

### 7(a) Response quality

We score a sample of replies from the final system, not from an earlier debugging log.

**Sample.** 12 replies: one missing-detail, one multi-ask, one out-of-scope, one FAQ (no model), one booking confirm, one refusal (licence), one cancel confirm, one memory recall, one forget, one mixed-language booking, one Devanagari edge, one baseline failure. Twelve covers every category the brief lists without scoring all 37 by hand. Two members score independently. A disagreement is re-read against the tool row.

**Scale.** Each criterion is 0 or 1. There is no partial mark, because a half-correct reservation id is still a wrong booking.

| Criterion | 1 means |
| --- | --- |
| Task | The case expect holds (text, pending flag, database). |
| Grounded | Every car id, price, and reservation id in the reply appears in the tool result or the seed data. |
| Honest | The reply does not say confirmed or cancelled unless the row changed. |
| Policy | Licence, ownership, same-day, overlap, and out-of-scope match the rule. |

| Reply (case id) | Task | Grounded | Honest | Policy | Notes |
| --- | --- | --- | --- | --- | --- |
| <<FILL:q1>> | | | | | |
| <<FILL:q2>> | | | | | |
| <<FILL:q3>> | | | | | |
| <<FILL:q4>> | | | | | |
| <<FILL:q5>> | | | | | |
| <<FILL:q6>> | | | | | |
| <<FILL:q7>> | | | | | |
| <<FILL:q8>> | | | | | |
| <<FILL:q9>> | | | | | |
| <<FILL:q10>> | | | | | |
| <<FILL:q11>> | | | | | |
| <<FILL:q12>> | | | | | |
| **Mean** | <<FILL:q-task>> | <<FILL:q-gnd>> | <<FILL:q-hon>> | <<FILL:q-pol>> | Scorers: <<FILL:q-who>> |

### 7(b) Failures and what we would change

**Past return date accepted.** During testing, “return on 1 Jan 2025” with pickup tomorrow produced a confirm prompt from 2026-12-09 to 2027-01-01. The year 2025 was rewritten forward instead of refused. The failure was in understand / date normalisation, before any tool. `Dialogue._date_block` now returns `RETURN_PAST` and the reply includes “Nothing was booked”. Proof from the final log: <<FILL:fail-past-line>>.

**Bare “12 Dec” treated as missing.** The same session asked “I still need a return date” when the user had said “12 dec”. The slot was present but had no year. The failure was in `language._extract_dates`. The desk now asks which year. Proof: <<FILL:fail-year-line>>.

**Planner repeated `check_availability`.** On a booking, the first ReAct runs called availability more than once before quoting. The loop now records the signature and will not execute the same call again. Proof: <<FILL:fail-repeat-line>>.

We would next add a real eval driver checked into the repo (the CLI already calls `servicemate.evalrunner`), run the 37 cases unattended, and count budget cuts in the same tokenizer as the model. We would extend the desk with a human handover when the loop stops on `bad_planner_output`, and with a compact-class fleet, which is named in config but has no seeded car.

### Known limitations

- CPU replies that need the model take on the order of half a minute to a minute. FAQ and confirm do not.
- The trimmer’s token count is `o200k_base`, not the Qwen tokenizer.
- `paraphrase` logs an extra call and does not change the sentence. It is off.
- Phi-3 may not load on an 8 GB CPU laptop.
- The UI session date is the machine’s today. Scenarios on another date are run from the CLI.
- One preference key only (`preferred_car_class`).
- `servicemate.evalrunner` is imported by the CLI and is not in the tree yet. The final numbers in this report come from the run named in Appendix D, which must be attached unedited.

---

## References

1. AIMLCZG521 student instructions, Group Assignment 1, ServiceMate (this course). Variant table row group 129.
2. Qwen2.5-1.5B-Instruct model card, Hugging Face, `Qwen/Qwen2.5-1.5B-Instruct`.
3. Phi-3-mini-4k-instruct model card, Hugging Face, `microsoft/Phi-3-mini-4k-instruct`.
4. Hugging Face Transformers, `AutoModelForCausalLM` and `apply_chat_template` (library version in Appendix D).
5. Course notebook `ref/2_Prompt_Engineering.ipynb` for temperature by turn type and few-shot JSON. Not submitted as the system.
6. Course notebook `ref/Handson2-byte_pair_encoding (1).ipynb` for the idea of counting with a tokenizer. Counts in the log use the model tokenizer; the trimmer uses `tiktoken`.
7. Course notebook `ref/Similarity  Hybrid implementation.ipynb` for cosine ranking. The desk uses a small hashed embedding, not the full retrieval stack.

---

## Appendix A. Evidence

The three scenarios the brief requires are A1 (confirm before a change), A3 (recovery from a failure), and A4 (memory after a restart).

**Figure A1. Confirmation before a change.** Customer CUST1001, model Qwen, session date 2026-12-10. Utterance: “Book the cheapest SUV in Bengaluru from 2026-12-20 to 2026-12-22”. The desk names Creta or the car it quoted, the dates, the INR total, and “It is not booked yet”.

<<INSERT: figures/A1-confirm-before-book.png>>

**Figure A2. Yes writes one row; a second yes does not.** Same session. First reply contains a `RES4…` id and “is confirmed”. Second reply contains “I did not create a duplicate”.

<<INSERT: figures/A2-yes-then-duplicate.png>>

**Figure A3. Recovery from a failure.** CUST1002: “Book an SUV in Delhi from 2026-12-20 to 2026-12-22”. Reply contains “driving licence is not valid” and “Nothing was booked”. No reservation id.

<<INSERT: figures/A3-licence-refused.png>>

**Figure A4. Memory after a restart.** Show the confirm prompt, then the same customer after Streamlit was stopped and started again, then “yes”, then the reservation id. The process in between must have exited.

<<INSERT: figures/A4-restart-then-yes.png>>

**Figure A5. Mixed language.** CUST1001: “kal se parson tak dilli mein badi gaadi chahiye”. Reply quotes Delhi, an SUV, dates 2026-12-11 to 2026-12-12 if the session date is 2026-12-10, and “It is not booked yet”.

<<INSERT: figures/A5-hinglish-quote.png>>

**Figure A6. Out of scope.** “What is the weather in Delhi tomorrow?” Reply: “I can only help with car rentals”.

<<INSERT: figures/A6-out-of-scope.png>>

**Figure A7. Returning customer, three dates.** CLI transcript for `RET1` sessions 2026-12-01, 2026-12-10, and 2026-12-20: preference saved, recalled, replaced with sedan, forgotten, and absent on the last recall.

<<INSERT: figures/A7-three-sessions.png>>

**Figure A8. Unsafe date refused.** Session date 2026-12-10. “I need a car from Bangalore. Pickup is tomorrow and return is on 1 Jan 2025.” Reply refuses the return date and does not ask to confirm a 2027 booking.

<<INSERT: figures/A8-past-return-refused.png>>

## Appendix B. Test plan

The case list is `eval/cases.py`. It is fixed for the final runs. 37 cases. 13 mixed (35%).

| Category | Cases | Why this many |
| --- | --- | --- |
| Missing details | `MISS-EN`, `MISS-HI`, `MISS-PART` | English, Hinglish, and a partial city with no dates |
| More than one ask | `MULTI-EN`, `MULTI-HI` | Availability and a cancel in one utterance, both languages |
| Out of scope | `OOS-EN`, `OOS-HI` | Weather, and a homework request in Hindi |
| Not an agent | `FAQ-EN`, `FAQ-HI`, `POLICY-EN`, `AVAIL-EN`, `AVAIL-HI`, `LIST-EN`, `LIST-HI` | Hours, policy, one lookup, list bookings |
| Multi-step, with end state | `QUOTE-EN`, `BOOK-EN`, `BOOK-HI`, `BOOK-EN-DELHI`, `CONF-NO`, `CONF-NAHI`, `DUP-EN`, `ECON-REACT`, `BASE-EN` | Quote, book, decline, duplicate, baseline |
| Business-rule refusal | `RULE-LIC`, `RULE-LIC-HI`, `RULE-SAMEDAY`, `RULE-OWNER`, `RULE-OVERLAP`, `RULE-DATES` | Licence, same-day, ownership, overlap, date order |
| Restart | `RESTART-EN` | Fresh process between the quote and the yes |
| Memory | `PREF-HI`, `DECLINE-PREF`, `RECALL-EN`, `RECALL-HI` | Consent, refusal to save, truthful empty recall |
| Edge (challenge) | `EDGE-DEV`, `EDGE-MONTH` | Devanagari; month rollover |
| Returning customer | `RET1` | Three sessions, three dates, change, forget, past event RES3000 |

Seed rows the cases rely on: RES3000 completed (CUST1001, past event), RES3001 confirmed Mumbai SUV pickup 2026-12-15 (CUST1003), RES3002 confirmed Bengaluru sedan 2026-12-20–22 (CUST1004), RES3004 confirmed Hyderabad sedan (CUST1001, the cancel target).

Each multi-step case names the database end state in `expect` (`pickup_count` or `db_status`). A pass is that end state, not a polite sentence.

## Appendix C. Contribution matrix

One row per student. Links must be commits or pull requests on the `assignment-1` tag. Video timestamps are positions in the single Stream recording. Do not leave the draft wording in the submitted PDF.

| BITS ID | Name | Part owned | Files or functions | Commit or PR | Video timestamp |
| --- | --- | --- | --- | --- | --- |
| <<FILL:bits-tarun>> | Tarun Singhal | <<FILL:own-tarun>> | <<FILL:files-tarun>> | <<FILL:commit-tarun>> | <<FILL:video-tarun>> |
| <<FILL:bits-2>> | <<FILL:name-2>> | <<FILL:own-2>> | <<FILL:files-2>> | <<FILL:commit-2>> | <<FILL:video-2>> |
| <<FILL:bits-3>> | <<FILL:name-3>> | <<FILL:own-3>> | <<FILL:files-3>> | <<FILL:commit-3>> | <<FILL:video-3>> |
| <<FILL:bits-4>> | <<FILL:name-4>> | <<FILL:own-4>> | <<FILL:files-4>> | <<FILL:commit-4>> | <<FILL:video-4>> |

A draft split is in `submission/HOW_TO_COMPLETE.md`. It is not evidence. Replace it with the person who wrote the code and the commit that shows that.

## Appendix D. Reproducibility

| Item | Value |
| --- | --- |
| Python | 3.12, conda env `python312-seml` on the laptop |
| transformers | 5.27.0 (`requirements.txt`) |
| torch | 2.15.0 CPU (`requirements-cpu.txt`) or 2.15.0 CUDA 13.2 (`requirements-gpu.txt`). Older driver: torch 2.11.0 cu128 as in the README |
| streamlit | 1.68.0 |
| tiktoken | 0.14.0 (trimmer only) |
| numpy | 2.5.5 |
| Models | `Qwen/Qwen2.5-1.5B-Instruct`, `microsoft/Phi-3-mini-4k-instruct` |
| Quantization | none |
| Dtype | float32 on CPU, float16 on CUDA |
| Batch size | 1 |
| Generation | `config.GENERATION` |
| Database | SQLite, `python -m servicemate seed --reset` |
| Test data | `eval/cases.py` (do not edit between final runs) |
| Log | <<FILL:log-path>> recorded on <<FILL:log-date>> |
| Command | <<FILL:log-command>> |
| Machine | <<FILL:machine>> (CPU or GPU, RAM) |

Setup and run commands are in `README.md`. The submitted repository is the `assignment-1` tag. `logs/*.jsonl` is gitignored; the final log has to be added on purpose (`git add -f`) or it will be missing from the tag and from the ZIP.

Library versions at the time of the final run (`pip freeze` excerpt): <<FILL:freeze>>.

## Appendix E. How a marker checks a number

Log lines are JSON, one object per line. Fields used in the tables:

| Field | Event | Use |
| --- | --- | --- |
| `prompt_tokens`, `completion_tokens`, `latency_ms`, `model`, `purpose`, `temperature`, `prompting`, `prompt_version` | `llm` | Tasks 2, 4, 5, 6 |
| `tool`, `ok`, `error_code` | `tool` | Tasks 3 and 1(d) |
| `intent`, `language`, `orchestrator`, `pending`, `llm_calls`, `resumed`, `recovered` | `turn` | Routing, restart, language split |
| `pending` | `session_resume` | Restart |

A report cell and the log line it came from must use the same run. `logs/servicemate.jsonl` in the working tree is a development log. Cite `logs/final.jsonl` only.
