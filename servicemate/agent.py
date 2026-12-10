"""Dialogue manager: state, routing, confirmation, ReAct and the baseline.

Transactional sentences are rendered from tool payloads. A model reply is
never trusted when it claims a booking or a cancellation.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import date

from servicemate.config import (
    AGENT_INTENTS,
    GENERATION,
    LOCATIONS,
    MAX_IDENTICAL_FAILURES,
    MAX_REACT_STEPS,
    MUTATING_TOOLS,
    PROMPT_DIR,
    Settings,
)
from servicemate.db import Database, parse_date
from servicemate.language import analyze
from servicemate.llm import LLMError, build_llm
from servicemate.memory import (
    add_episode,
    clean_state,
    episodes,
    forget_fact,
    forgotten_hashes,
    recall_text,
    render_memory,
    render_short_term,
    save_fact,
    semantic_facts,
    trim_context,
)
from servicemate.phrases import (
    ALREADY,
    ASK_MISSING,
    AVAIL_HEADER,
    CANCELLED,
    COULD_NOT,
    CONFIRMED,
    CONSENT,
    DATE_ORDER,
    DECLINED,
    DECLINED_CANCEL,
    FAQ_MARKER,
    FORGET_WHAT,
    FORGOT,
    LICENSE,
    NO_CARS,
    NOT_BOOKED_YET,
    NOT_CANCELLED_YET,
    NOTHING_BOOKED,
    NOTHING_CANCELLED,
    NOTHING_TO_CANCEL,
    NOT_OWNER,
    OOS,
    OVERLAP,
    PAST_DATE,
    RETURN_PAST,
    PAST_HEADER,
    PREFERENCE_KEPT,
    QUOTE_HEADER,
    SAME_DAY,
    WHICH_RES,
)
from servicemate.policy import baseline_plan
from servicemate.tokens import estimate_tokens, set_model, tokenizer_name
from servicemate.tools import ToolGateway, _dates_overlap, booking_block_reason, resolve_car_id
from servicemate.validate import check_extract, is_business, merge_understanding, parse_json_object

ACTIONS = {
    "check_availability",
    "get_quote",
    "make_reservation",
    "cancel_reservation",
    "list_reservations",
    "get_reservation",
    "respond",
    "ask_user",
}
CLAIM_WORDS = ("is confirmed", "is cancelled", "has been booked", "i have booked", "i have cancelled")
SLOT_LABELS = {
    "location": "the pickup city",
    "pickup_date": "a pickup date",
    "return_date": "a return date",
    "car_class": "a car class",
}


class Dialogue:
    def __init__(self, db: Database, settings: Settings, log, *, customer_id: str, session_id: str, session_date: str, llm=None):
        self.db = db
        self.settings = settings
        self.log = log
        self.llm = llm or build_llm(settings)
        # Budget and message token counts use the tokenizer of this model.
        set_model(None if settings.llm == "fake" else settings.model)
        self._prompt_parts: dict | None = None
        self.customer_id = customer_id
        self.session_date = session_date
        self.gateway = ToolGateway(db, customer_id, session_date)
        loaded = db.load_state(session_id)
        self.resumed = loaded is not None
        if loaded:
            self.state = loaded
            self.state["session_date"] = session_date
            self.log.write(
                {
                    "event": "session_resume",
                    "session_id": session_id,
                    "customer_id": customer_id,
                    "pending": bool(self.state.get("pending_action")),
                }
            )
        else:
            self.state = {
                "session_id": session_id,
                "customer_id": customer_id,
                "session_date": session_date,
                "turn": 0,
                "slots": {},
                "pending_action": None,
                "consent_pending": None,
                "last_mutation": None,
                "running_summary": "",
            }
            self.db.save_state(self.state, resumed=False)
        self.turn_llm: list = []
        self.turn_tools: list[str] = []
        self.trace: list[dict] = []
        self.recovered = False
        self.route_used = "workflow"

    def handle(self, text: str) -> dict:
        self.turn_llm = []
        self.turn_tools = []
        self.trace = []
        self.recovered = False
        self.route_used = "workflow"
        self.latest_text = text
        if self.db.customer(self.customer_id) is None:
            return self._finish_text("unknown", "en", 0.0, "I cannot find that customer account.")
        self.state["turn"] = int(self.state.get("turn", 0)) + 1
        self.db.add_message(self.state["session_id"], "user", text, self.state["turn"])
        code = analyze(text, parse_date(self.session_date), enabled=self.settings.language_enabled)
        self._code_intent = code.intent
        if self.state.get("pending_action") and code.yes_no in {"yes", "no"}:
            self.route_used = "confirm"
            reply = self._resolve_pending(code.yes_no)
            return self._finish(code.intent or "confirm", code, reply)
        if self.state.get("consent_pending") and code.yes_no in {"yes", "no"}:
            self.route_used = "consent"
            reply = self._resolve_consent(code.yes_no)
            return self._finish("preference", code, reply)
        if (
            code.yes_no == "yes"
            and _pure(text)
            and self.state.get("last_mutation")
            and not self.state.get("pending_action")
        ):
            self.route_used = "confirm"
            last = self.state["last_mutation"]
            if last.get("tool") == "cancel_reservation":
                reply = f"Reservation {last['reservation_id']} {CANCELLED}. {ALREADY}."
            else:
                reply = f"Reservation {last['reservation_id']} {CONFIRMED}. {ALREADY}."
            return self._finish("confirm", code, reply)
        if self.state.get("pending_action") and code.yes_no is None:
            self.state["pending_action"] = None
        if self.state.get("consent_pending") and code.yes_no is None:
            self.state["consent_pending"] = None

        understood = self._carry_over(text, code.to_json())
        if understood["intent"] in {"book", "quote", "multi"} and self._licence_blocks_new_rental():
            self.route_used = "workflow"
            reply = f"Your {LICENSE}. {NOTHING_BOOKED}."
            return self._finish(understood["intent"], code, reply, understood=understood)
        known = dict(self.state.get("slots") or {})
        known.update({key: value for key, value in (understood.get("slots") or {}).items() if value})
        unclear = (understood.get("slots") or {}).get("unclear_date")
        if unclear and understood["intent"] in {"book", "quote", "availability", "multi"} and not known.get("return_date"):
            for key, value in (understood.get("slots") or {}).items():
                if value and key != "unclear_date":
                    self.state["slots"][key] = value
            self.route_used = "workflow"
            # Keep the open question in state so a bare "2027" next turn can answer it.
            self.state["unclear_date"] = unclear
            self.state["open_intent"] = understood["intent"]
            reply = f"Which year is {unclear}?"
            return self._finish(understood["intent"], code, reply, understood=understood)
        missing = _missing_for(understood["intent"], known)
        needs_model = understood["confidence"] < 0.75 or (
            understood["intent"] in AGENT_INTENTS and not missing
        )
        if understood.get("carried_over"):
            # The turn only answered the question the desk asked. The intent
            # comes from state, so the model is not asked to guess it again.
            needs_model = False
        if needs_model:
            understood = self._extract_with_model(text, code)
        else:
            self.trace.append(
                {"phase": "understand", "prompt_tokens": 0, "completion_tokens": 0, "note": "code", "intent": understood["intent"]}
            )
        for key, value in (understood.get("slots") or {}).items():
            if value:
                self.state["slots"][key] = value
        self.state["subintents"] = list(understood.get("subintents") or [])
        self._apply_saved_preference(understood)
        reply = self._dispatch(understood)
        if reply.startswith(ASK_MISSING):
            self.state["open_intent"] = understood.get("intent")
        else:
            self.state["open_intent"] = None
            self.state["unclear_date"] = None
        return self._finish(understood.get("intent", "unknown"), code, reply, understood=understood)

    def _carry_over(self, text: str, understood: dict) -> dict:
        """Treat a short answer as the reply to the question the desk asked.

        After "I still need a return date", "I will return on 12 Dec" has no
        booking words and one date. Without this, that date became the
        pickup date and the intent was lost. After "Which year is 5 Jan?",
        "2027" completes the return date.
        """
        open_intent = self.state.get("open_intent")
        if not open_intent or understood.get("intent") not in {"unknown", open_intent}:
            if understood.get("intent") not in {"unknown", "greeting"}:
                self.state["open_intent"] = None
                self.state["unclear_date"] = None
            return understood
        slots = dict(understood.get("slots") or {})
        known = self.state.get("slots") or {}
        unclear = self.state.get("unclear_date")
        year = re.search(r"\b(20\d{2})\b", text or "")
        if unclear and year and not slots.get("return_date"):
            resolved = analyze(f"{unclear} {year.group(1)}", parse_date(self.session_date)).slots.get("pickup_date")
            if resolved:
                if slots.get("pickup_date") == resolved:
                    slots.pop("pickup_date")
                slots["return_date"] = resolved
                self.state["unclear_date"] = None
        elif known.get("pickup_date") and not known.get("return_date") and slots.get("pickup_date") and not slots.get("return_date"):
            slots["return_date"] = slots.pop("pickup_date")
        if not any(slots.get(key) for key in ("location", "pickup_date", "return_date", "car_class", "reservation_id")):
            return understood
        merged = dict(understood)
        merged["intent"] = open_intent
        merged["subintents"] = list(self.state.get("subintents") or [])
        merged["slots"] = slots
        merged["confidence"] = 0.9
        merged["carried_over"] = True
        return merged

    def _hint_lines(self, code) -> list[str]:
        """What the language module read, given to the model as hints (V22).

        The v2 system prompt tells the model to trust these. Before, the
        prompt said so but no hints were sent. Off in the English-only ablation.
        """
        if not self.settings.language_enabled or code is None:
            return []
        return [f"CANONICAL_HINTS: {code.canonical}"]

    def extraction_messages(self, text: str, code) -> list[dict]:
        """The exact extract prompt. Also used by extract_eval for scoring."""
        return self._messages(
            text,
            extra=[
                f"SESSION_DATE: {self.session_date}",
                f"LANGUAGE_CANONICALIZER: {'on' if self.settings.language_enabled else 'off'}",
                *self._hint_lines(code),
                "Return one JSON object with keys intent, subintents, slots, missing_slots and confidence.",
                "USER_TEXT:",
                text,
            ],
        )

    def _extract_with_model(self, text: str, code) -> dict:
        messages = self.extraction_messages(text, code)
        try:
            result = self._llm(messages, "extract")
        except LLMError as exc:
            self.recovered = True
            self.trace.append({"phase": "understand", "prompt_tokens": 0, "completion_tokens": 0, "note": str(exc)})
            return code.to_json()
        obj = parse_json_object(result.text)
        errors = check_extract(obj, parse_date(self.session_date)) if obj else ["not json"]
        if any(not is_business(error) for error in errors):
            self.recovered = True
            repair = self._messages(
                text,
                extra=[
                    f"SESSION_DATE: {self.session_date}",
                    f"LANGUAGE_CANONICALIZER: {'on' if self.settings.language_enabled else 'off'}",
                    *self._hint_lines(code),
                    "The previous output failed these checks: " + "; ".join(errors),
                    "Return one corrected JSON object only.",
                    "USER_TEXT:",
                    text,
                ],
            )
            try:
                repaired = self._llm(repair, "repair")
                obj = parse_json_object(repaired.text)
            except LLMError:
                obj = None
        merged = merge_understanding(obj, code.to_json())
        if obj is None:
            self.recovered = True
        self.trace.append(
            {
                "phase": "understand",
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "note": "llm",
                "intent": merged.get("intent"),
                "recovered": self.recovered,
            }
        )
        return merged

    def _apply_saved_preference(self, understood: dict) -> None:
        if understood.get("intent") != "book":
            return
        slots = self.state["slots"]
        if slots.get("car_class"):
            return
        if not slots.get("use_preference") and "usual" not in (understood.get("slots") or {}):
            return
        facts = semantic_facts(self.db, self.customer_id)
        for fact in facts:
            if fact["fact_key"] == "preferred_car_class":
                slots["car_class"] = fact["fact_value"]

    def _dispatch(self, understood: dict) -> str:
        intent = understood.get("intent") or "unknown"
        unserved = self.state["slots"].get("unserved_location")
        if unserved and intent in {"book", "availability", "quote", "multi"}:
            self.route_used = "workflow"
            cities = ", ".join(LOCATIONS)
            return f"I do not have cars in {unserved}. I can help in {cities}. {NOTHING_BOOKED}."
        block = self._date_block(self.state["slots"])
        if block and intent in {"book", "availability", "quote", "multi"}:
            self.route_used = "workflow"
            return f"{block} {NOTHING_BOOKED}."
        if self._wants_booking(intent) and self._has_date_overlap():
            self.route_used = "workflow"
            return f"You {OVERLAP}. {NOTHING_BOOKED}."
        subs = list(self.state.get("subintents") or [])
        if intent == "multi" and "list" in subs:
            # More than one ask: list the rentals, then handle what is left.
            listing = _format_list(self._tool("list_reservations", {}).as_dict())
            rest = [item for item in subs if item != "list"]
            self.state["subintents"] = rest
            rest_intent = _single_goal(rest)
            if rest_intent is None:
                return listing
            return listing + "\n" + self._dispatch({**understood, "intent": rest_intent})
        mode = self.settings.orchestrator
        if intent == "out_of_scope":
            self.route_used = "workflow"
            return OOS + "."
        if intent in {"preference", "forget", "recall"} or (
            mode != "react" and intent in {"faq", "greeting", "list", "availability", "unknown"}
        ):
            self.route_used = "workflow"
            return self._workflow(intent)
        if mode == "baseline" and intent in AGENT_INTENTS | {"availability", "list"}:
            self.route_used = "baseline"
            return self._baseline(intent)
        self.route_used = "react"
        return self._react(intent)

    def _wants_booking(self, intent: str) -> bool:
        if intent == "book" or getattr(self, "_code_intent", "") == "book":
            return True
        return intent == "multi" and "book" in (self.state.get("subintents") or [])

    def _has_date_overlap(self) -> bool:
        slots = self.state["slots"]
        pickup = slots.get("pickup_date")
        ret = slots.get("return_date")
        if not pickup or not ret:
            return False
        rows = self.db.conn.execute(
            """
            SELECT pickup_date, return_date FROM reservations
            WHERE customer_id=? AND status='confirmed'
            """,
            (self.customer_id,),
        ).fetchall()
        for row in rows:
            if _dates_overlap(pickup, ret, row["pickup_date"], row["return_date"]):
                return True
        return False

    def _licence_blocks_new_rental(self) -> bool:
        customer = self.db.customer(self.customer_id)
        if customer is None:
            return False
        return str(customer["license_valid_until"]) < self.session_date

    def _date_block(self, slots: dict) -> str | None:
        pickup = slots.get("pickup_date")
        ret = slots.get("return_date")
        if not pickup or not ret:
            return None
        try:
            start = parse_date(pickup)
            end = parse_date(ret)
            today = parse_date(self.session_date)
        except ValueError:
            return "Those dates are not valid."
        if start < today:
            return PAST_DATE + "."
        if end < today:
            return f"{RETURN_PAST} ({ret})."
        if end <= start:
            return DATE_ORDER + "."
        return None

    def _workflow(self, intent: str) -> str:
        slots = self.state["slots"]
        if intent == "greeting" or intent == "unknown":
            return "Hello. I can check cars, book a rental, or cancel one. What do you need?"
        if intent == "faq":
            return (
                f"{FAQ_MARKER} is open from 08:00 to 20:00 IST, all seven days. "
                "I can check availability, quote a car, book after you confirm, or cancel a booking that is not picking up today. "
                f"{SAME_DAY}."
            )
        if intent == "recall":
            return recall_text(self.db, self.customer_id)
        if intent == "preference":
            car_class = slots.get("car_class")
            if not car_class:
                return f"{ASK_MISSING} a car class before I save a preference."
            self.state["consent_pending"] = {"fact_key": "preferred_car_class", "fact_value": car_class}
            return f"{CONSENT} that your preferred car class is {car_class}?"
        if intent == "forget":
            return self._forget()
        if intent == "list":
            result = self._tool("list_reservations", {})
            return _format_list(result.as_dict())
        if intent == "availability":
            missing = [name for name in ("location", "pickup_date", "return_date") if not slots.get(name)]
            if missing:
                return _ask(missing)
            result = self._tool(
                "check_availability",
                {
                    "location": slots.get("location"),
                    "pickup_date": slots.get("pickup_date"),
                    "return_date": slots.get("return_date"),
                    "car_class": slots.get("car_class"),
                },
            )
            return _format_availability(result.as_dict())
        return "Hello. I can check cars, book a rental, or cancel one. What do you need?"

    def _forget(self) -> str:
        facts = semantic_facts(self.db, self.customer_id)
        blob = (getattr(self, "latest_text", "") or "").lower()
        keys = []
        if any(word in blob for word in ("prefer", "pasand", "class", "suv", "sedan", "economy", "luxury", "usual")):
            keys = ["preferred_car_class"]
        if not keys:
            return FORGET_WHAT + "?"
        removed = []
        for key in keys:
            outcome = forget_fact(self.db, self.customer_id, key, self.session_date)
            removed.append(key.replace("_", " "))
            # This session's state is saved again at the end of the turn, so
            # clean the copy in memory too, or the fact would be written back.
            clean_state(self.state, key, outcome.get("value") or "")
        if not facts and not removed:
            return FORGET_WHAT + "?"
        return f"{FORGOT} {', '.join(removed)}. It has been removed from saved preferences and from notes that only recorded it."

    def _react(self, intent: str) -> str:
        missing = _missing_for(intent, self.state["slots"])
        if missing and intent != "cancel":
            return _ask(missing)
        observations: list[dict] = []
        failed: list[str] = []
        attempts: dict[str, int] = {}
        for step in range(1, MAX_REACT_STEPS + 1):
            messages = self._messages(
                "",
                system_file="react.txt",
                extra=[self._planner_block(intent, observations, failed)],
            )
            try:
                result = self._llm(messages, "react")
            except LLMError:
                return f"{COULD_NOT}. The model could not be reached. {NOTHING_BOOKED}."
            self.trace.append(
                {
                    "phase": "plan" if step == 1 else "observe",
                    "step": step,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "temperature": result.temperature,
                }
            )
            action = parse_json_object(result.text) or {}
            name = action.get("action")
            if name not in ACTIONS:
                self.recovered = True
                failed.append("bad-json")
                observations.append(
                    {"tool": "planner", "ok": False, "data": {}, "error_code": "bad_planner_output", "error_message": "Planner output was not usable."}
                )
                if step >= 2:
                    return f"{COULD_NOT}. {NOTHING_BOOKED}."
                continue
            args = _coerce_action_input(name, action.get("action_input") or {}, self.state["slots"], self.db)
            thought = action.get("thought") or ""
            self.trace.append({"phase": "plan_detail", "step": step, "thought": thought, "action": name})
            if name in {"respond", "ask_user"}:
                self.trace.append({"phase": "respond", "prompt_tokens": 0, "completion_tokens": 0})
                rendered = _render_known(intent, observations)
                if rendered:
                    return rendered
                reply = action.get("reply") or ""
                if any(word in reply.lower() for word in CLAIM_WORDS):
                    return f"{COULD_NOT}. {NOTHING_BOOKED}."
                if intent == "cancel":
                    return f"{COULD_NOT}. {NOTHING_CANCELLED}."
                return reply or f"{COULD_NOT}. {NOTHING_BOOKED}."
            signature = f"{name}:{args.get('car_id', '')}:{args.get('reservation_id', '')}"
            attempts[signature] = attempts.get(signature, 0) + 1
            if attempts[signature] > 1:
                observations.append(
                    {
                        "tool": name,
                        "ok": False,
                        "data": {"car_id": args.get("car_id", "")},
                        "error_code": "repeated_call",
                        "error_message": "That call already failed. Choose a different action.",
                    }
                )
                failed.append(signature)
                self.trace.append({"phase": "observe", "tool": name, "ok": False, "error_code": "repeated_call"})
                if attempts[signature] > MAX_IDENTICAL_FAILURES:
                    return f"{COULD_NOT}. {NOTHING_BOOKED}."
                continue
            if name in MUTATING_TOOLS:
                blocked = None
                if name == "make_reservation":
                    blocked = booking_block_reason(
                        self.db,
                        self.customer_id,
                        args.get("car_id") or "",
                        args.get("pickup_date") or self.state["slots"].get("pickup_date") or "",
                        args.get("return_date") or self.state["slots"].get("return_date") or "",
                        self.session_date,
                    )
                if blocked:
                    if blocked == OVERLAP:
                        self.trace.append({"phase": "observe", "tool": name, "ok": False, "error_code": "overlapping_reservation"})
                        return f"You {OVERLAP}. {NOTHING_BOOKED}."
                    observations.append(
                        {
                            "tool": name,
                            "ok": False,
                            "data": {"car_id": args.get("car_id", "")},
                            "error_code": "booking_blocked",
                            "error_message": blocked,
                        }
                    )
                    failed.append(signature)
                    self.trace.append({"phase": "observe", "tool": name, "ok": False, "error_code": "booking_blocked"})
                    continue
                return self._stage_mutation(name, args, observations)
            tool_result = self._tool(name, args)
            payload = tool_result.as_dict()
            if tool_result.error_code == "unknown_car":
                payload["error_message"] = (
                    payload.get("error_message", "")
                    + " Copy car_id from the CARS line."
                ).strip()
            observations.append(payload)
            self.trace.append(
                {"phase": "act", "tool": name, "ok": tool_result.ok, "error_code": tool_result.error_code}
            )
            self.trace.append(
                {"phase": "observe", "tool": name, "ok": tool_result.ok, "error_code": tool_result.error_code}
            )
            if not tool_result.ok:
                failed.append(signature)
        return f"{COULD_NOT}. {NOTHING_BOOKED}."

    def _baseline(self, intent: str) -> str:
        missing = _missing_for(intent, self.state["slots"])
        if missing and intent != "cancel":
            return _ask(missing)
        observations: list[dict] = []
        for step in baseline_plan(intent, self.state["slots"]):
            name = step["action"]
            args = step.get("action_input") or {}
            self.trace.append({"phase": "plan", "thought": step.get("thought", ""), "prompt_tokens": 0, "completion_tokens": 0, "action": name})
            if name in {"respond", "ask_user"}:
                return _render_known(intent, observations) or f"{COULD_NOT}. {NOTHING_BOOKED}."
            if name in MUTATING_TOOLS:
                return self._stage_mutation(name, args, observations)
            tool_result = self._tool(name, args)
            observations.append(tool_result.as_dict())
            self.trace.append({"phase": "act", "tool": name, "ok": tool_result.ok, "error_code": tool_result.error_code})
            self.trace.append({"phase": "observe", "tool": name, "ok": tool_result.ok, "error_code": tool_result.error_code})
            if not tool_result.ok:
                tail = NOTHING_CANCELLED if intent == "cancel" else NOTHING_BOOKED
                return f"{COULD_NOT}. {_sentence(tool_result.error_message)} {tail}."
        self.trace.append({"phase": "respond", "prompt_tokens": 0, "completion_tokens": 0})
        return _render_known(intent, observations) or f"{COULD_NOT}. {NOTHING_BOOKED}."

    def _stage_mutation(self, name: str, args: dict, observations: list[dict]) -> str:
        self.trace.append({"phase": "respond", "prompt_tokens": 0, "completion_tokens": 0, "note": "await_confirmation"})
        if name == "make_reservation":
            car_id = args.get("car_id") or ""
            pickup = args.get("pickup_date") or self.state["slots"].get("pickup_date")
            ret = args.get("return_date") or self.state["slots"].get("return_date")
            reason = booking_block_reason(self.db, self.customer_id, car_id, pickup, ret, self.session_date)
            if reason:
                return f"{COULD_NOT}. {reason}. {NOTHING_BOOKED}."
            quote = _find_quote(observations, car_id)
            if quote is None:
                priced = self._tool("get_quote", {"car_id": car_id, "pickup_date": pickup, "return_date": ret})
                if not priced.ok:
                    return f"{COULD_NOT}. {_sentence(priced.error_message)} {NOTHING_BOOKED}."
                quote = priced.data
            token = "TOK-" + uuid.uuid4().hex[:12]
            self.state["pending_action"] = {
                "tool": "make_reservation",
                "args": {
                    "car_id": car_id,
                    "pickup_date": pickup,
                    "return_date": ret,
                    "confirmation_token": token,
                },
                "preview": quote,
            }
            return (
                f"Please confirm: reserve {quote['model_name']} ({quote['car_id']}, {quote['car_class']}) "
                f"in {quote['location']} from {pickup} to {ret}, {quote['days']} days, total INR {quote['total_inr']}. "
                f"Reply yes to book or no to stop. {NOT_BOOKED_YET}."
            )
        reservation_id = args.get("reservation_id") or self.state["slots"].get("reservation_id")
        if not reservation_id:
            listed = self._tool("list_reservations", {})
            confirmed = [
                item for item in (listed.data.get("reservations") or []) if item["status"] == "confirmed"
            ]
            if len(confirmed) == 1:
                reservation_id = confirmed[0]["reservation_id"]
            elif not confirmed:
                return f"{NOTHING_TO_CANCEL}. {NOTHING_CANCELLED}."
            else:
                return WHICH_RES + "? " + ", ".join(item["reservation_id"] for item in confirmed)
        current = self.gateway.call("get_reservation", {"reservation_id": reservation_id}, confirmed=False)
        self._log_tool(current)
        if not current.ok:
            return f"{COULD_NOT}. {_sentence(current.error_message)} {NOTHING_CANCELLED}."
        if current.data.get("pickup_date") == self.session_date:
            return f"{SAME_DAY}. {NOTHING_CANCELLED}."
        if current.data.get("status") != "confirmed":
            return f"{COULD_NOT}. Only a confirmed reservation can be cancelled. {NOTHING_CANCELLED}."
        token = "TOK-" + uuid.uuid4().hex[:12]
        self.state["pending_action"] = {
            "tool": "cancel_reservation",
            "args": {"reservation_id": reservation_id, "confirmation_token": token},
            "preview": current.data,
        }
        prefix = ""
        avail = _format_availability_from(observations)
        if avail:
            prefix = avail + " "
        return (
            f"{prefix}Please confirm cancellation of {reservation_id}, pickup {current.data['pickup_date']}. "
            f"Reply yes to cancel or no to stop. {NOT_CANCELLED_YET}."
        )

    def _resolve_pending(self, answer: str) -> str:
        pending = self.state.get("pending_action") or {}
        self.state["pending_action"] = None
        if answer == "no":
            if pending.get("tool") == "cancel_reservation":
                return f"{DECLINED_CANCEL}. {NOTHING_CANCELLED}."
            return f"{DECLINED}. {NOTHING_BOOKED}."
        result = self._tool(pending["tool"], pending.get("args") or {}, confirmed=True)
        self.trace.append(
            {"phase": "act", "tool": pending["tool"], "ok": result.ok, "error_code": result.error_code}
        )
        self.trace.append({"phase": "observe", "tool": pending["tool"], "ok": result.ok, "error_code": result.error_code})
        if not result.ok:
            tail = NOTHING_CANCELLED if pending["tool"] == "cancel_reservation" else NOTHING_BOOKED
            return f"{COULD_NOT}. {_sentence(result.error_message)} {tail}."
        if pending["tool"] == "make_reservation":
            data = result.data
            self.state["last_mutation"] = {
                "tool": "make_reservation",
                "reservation_id": data["reservation_id"],
            }
            if not data.get("duplicate"):
                add_episode(
                    self.db,
                    self.customer_id,
                    "reservation_confirmed",
                    f"reservation {data['reservation_id']} confirmed, {data['car_class']}, {data['location']}, {data['pickup_date']} to {data['return_date']}",
                    self.session_date,
                    data["reservation_id"],
                )
            extra = f" {ALREADY}." if data.get("duplicate") else ""
            return (
                f"Reservation {data['reservation_id']} {CONFIRMED} for {data['model_name']} ({data['car_id']}) "
                f"from {data['pickup_date']} to {data['return_date']}. Total INR {data['total_inr']}.{extra}"
            )
        data = result.data
        self.state["last_mutation"] = {"tool": "cancel_reservation", "reservation_id": data["reservation_id"]}
        if not data.get("duplicate"):
            add_episode(
                self.db,
                self.customer_id,
                "reservation_cancelled",
                f"reservation {data['reservation_id']} cancelled",
                self.session_date,
                data["reservation_id"],
            )
        extra = f" {ALREADY}." if data.get("duplicate") else ""
        return f"Reservation {data['reservation_id']} {CANCELLED}.{extra}"

    def _resolve_consent(self, answer: str) -> str:
        pending = self.state.get("consent_pending") or {}
        self.state["consent_pending"] = None
        if answer == "no":
            return PREFERENCE_KEPT + "."
        save_fact(
            self.db,
            self.customer_id,
            pending["fact_key"],
            pending["fact_value"],
            self.session_date,
        )
        label = pending["fact_key"].replace("_", " ")
        return f"I have saved {label}: {pending['fact_value']}."

    def _planner_block(self, intent: str, observations: list[dict], failed: list[str]) -> str:
        return "\n".join(
            [
                f"SESSION_DATE: {self.session_date}",
                f"INTENT: {intent}",
                "SUBINTENTS: " + json.dumps(self.state.get("subintents") or [], ensure_ascii=True),
                "SLOTS: " + json.dumps(self.state["slots"], ensure_ascii=True),
                _cars_line(observations),
                "OBSERVATIONS: " + json.dumps(observations, ensure_ascii=True),
                "FAILED_SIGNATURES: " + json.dumps(failed, ensure_ascii=True),
            ]
        )

    def _messages(self, text: str, extra: list[str] | None = None, system_file: str | None = None) -> list[dict]:
        if system_file:
            system = (PROMPT_DIR / system_file).read_text(encoding="utf-8")
        else:
            system = _load_system(self.settings)
        history = render_short_term(
            self.db.messages(self.state["session_id"]),
            self.settings.short_term,
            self.state.get("running_summary", ""),
            blocked=forgotten_hashes(self.db, self.customer_id),
        )
        memory = render_memory(
            self.db,
            self.customer_id,
            text or json.dumps(self.state.get("slots", {})),
            self.settings.memory_ranker,
            session_date=self.session_date,
        )
        trimmed = trim_context(
            {
                "system": system,
                "state": "STATE: " + json.dumps(
                    {"slots": self.state.get("slots", {}), "pending": bool(self.state.get("pending_action"))},
                    ensure_ascii=True,
                ),
                "memory": memory,
                "history": history["text"],
                # The turn's own lines (user text, planner block) count too.
                "hint": "\n".join(extra or []),
            },
            self.settings.budget_strategy,
            budget=self.settings.context_budget,
        )
        slots = self.state.get("slots") or {}
        # Task 4(b)/4(e) evidence: how the prompt is shared between its parts,
        # what the budget cut, and which known details the history no longer shows.
        self._prompt_parts = {
            **trimmed["part_tokens"],
            "budget": trimmed["budget"],
            "budget_strategy": trimmed["strategy"],
            "history_lines_cut": trimmed["history_lines_cut"],
            "memory_lines_cut": trimmed["memory_lines_cut"],
            "short_term": history["strategy"],
            "messages_total": len(history["messages"]) + history["dropped"],
            "messages_dropped": history["dropped"],
            "history_missing": sorted(
                key
                for key in ("location", "pickup_date", "return_date", "car_class", "reservation_id")
                if slots.get(key) and str(slots[key]).lower() not in trimmed["history"].lower()
            ),
            "tokenizer": tokenizer_name(),
        }
        pieces = [trimmed["state"], trimmed["memory"], trimmed["history"], *(extra or [])]
        if text and not any("USER_TEXT:" in piece for piece in pieces):
            pieces.append(text)
        user = "\n".join(part for part in pieces if part)
        return [
            {"role": "system", "content": trimmed["system"]},
            {"role": "user", "content": user},
        ]

    def _tool(self, name: str, args: dict, *, confirmed: bool = False):
        started = time.perf_counter()
        result = self.gateway.call(name, args, confirmed=confirmed)
        result.latency_ms = (time.perf_counter() - started) * 1000  # type: ignore[attr-defined]
        self._log_tool(result)
        return result

    def _log_tool(self, result) -> None:
        self.turn_tools.append(result.tool)
        self.log.write(
            {
                "event": "tool",
                "session_id": self.state["session_id"],
                "customer_id": self.customer_id,
                "turn": self.state.get("turn"),
                "tool": result.tool,
                "ok": result.ok,
                "error_code": result.error_code or "",
                "latency_ms": round(getattr(result, "latency_ms", 0.0), 3),
            }
        )

    def _llm(self, messages: list[dict], purpose: str):
        options = dict(GENERATION[purpose])
        if self.settings.temperature is not None and purpose in {"extract", "react", "repair"}:
            # Task 2(d) experiment: the same turns at another temperature.
            options["temperature"] = self.settings.temperature
            options["top_p"] = self.settings.top_p if self.settings.top_p is not None else options["top_p"]
        parts, self._prompt_parts = self._prompt_parts, None
        result = self.llm.complete(
            messages=messages,
            purpose=purpose,
            temperature=options["temperature"],
            top_p=options["top_p"],
            max_tokens=options["max_tokens"],
        )
        self.turn_llm.append(result)
        self.log.write(
            {
                "event": "llm",
                "session_id": self.state["session_id"],
                "customer_id": self.customer_id,
                "turn": self.state.get("turn"),
                "purpose": purpose,
                "model": result.model,
                "temperature": result.temperature,
                "top_p": options["top_p"],
                "max_tokens": options["max_tokens"],
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "latency_ms": round(result.latency_ms, 3),
                "prompt_version": self.settings.prompt_version,
                "prompting": self.settings.prompting,
                "tokenizer": result.tokenizer or result.model,
                "prompt_parts": parts,
                "ok": True,
            }
        )
        return result

    def _finish(self, intent: str, code, reply: str, understood: dict | None = None) -> dict:
        view = render_short_term(
            self.db.messages(self.state["session_id"]),
            self.settings.short_term,
            self.state.get("running_summary", ""),
            blocked=forgotten_hashes(self.db, self.customer_id),
        )
        self.state["running_summary"] = view["summary"]
        self.db.add_message(self.state["session_id"], "assistant", reply, self.state["turn"])
        self.db.save_state(self.state, resumed=self.resumed)
        prompt_tokens = sum(item.prompt_tokens for item in self.turn_llm)
        completion_tokens = sum(item.completion_tokens for item in self.turn_llm)
        # The customer's own message in the model's tokenizer: the V22 token
        # cost of Hinglish vs English, even on turns that need no model call.
        user_tokens = estimate_tokens(getattr(self, "latest_text", "") or "")
        self.log.write(
            {
                "event": "turn",
                "session_id": self.state["session_id"],
                "customer_id": self.customer_id,
                "turn": self.state.get("turn"),
                "intent": intent,
                "language": code.language,
                "mix_ratio": round(code.mix_ratio, 3),
                "orchestrator": self.route_used,
                "pending": bool(self.state.get("pending_action")),
                "llm_calls": len(self.turn_llm),
                "tool_count": len(self.turn_tools),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "user_tokens": user_tokens,
                "resumed": self.resumed,
                "recovered": self.recovered,
                "prompt_version": self.settings.prompt_version,
            }
        )
        listed = self.gateway.call("list_reservations", {}, confirmed=False)
        # The read above is for the caller, not a model action, so it is not logged as a tool call.
        facts = semantic_facts(self.db, self.customer_id)
        return {
            "reply": reply,
            "intent": intent,
            "language": code.language,
            "mix_ratio": round(code.mix_ratio, 3),
            "pending": bool(self.state.get("pending_action")),
            "llm_calls": len(self.turn_llm),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tools": list(self.turn_tools),
            "memory_facts": facts,
            "episodes": [item["summary"] for item in episodes(self.db, self.customer_id)],
            "reservations": (listed.data.get("reservations") if listed.ok else []),
            "resumed": self.resumed,
            "orchestrator": self.route_used,
            "recovered": self.recovered,
            "user_tokens": user_tokens,
            "trace": self.trace,
            "prompt_version": self.settings.prompt_version,
            "language_code": self.settings.language_code,
        }

    def _finish_text(self, intent: str, language: str, mix: float, reply: str) -> dict:
        code = analyze("", date.today(), enabled=False)
        code.language = language
        code.mix_ratio = mix
        code.intent = intent
        return self._finish(intent, code, reply)


def _load_system(settings: Settings) -> str:
    name = "system_v2.txt" if settings.prompt_version == "v2" else "system_v1.txt"
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    if settings.prompting == "fewshot":
        text += "\n\n" + (PROMPT_DIR / "fewshot_examples.txt").read_text(encoding="utf-8")
    else:
        text += "\n\nReturn JSON only. Decide the intent first, then the slots."
    return text


def _sentence(text: str | None) -> str:
    """A tool message as a sentence, so the next sentence does not run on."""
    text = (text or "").strip()
    return text if text.endswith((".", "?", "!")) else text + "."


def _single_goal(subs: list[str]) -> str | None:
    """The intent left once one part of a multi-ask has been answered."""
    if "availability" in subs and "cancel" in subs:
        return "multi"
    for goal in ("book", "cancel", "quote", "availability", "list"):
        if goal in subs:
            return goal
    return None


def _missing_for(intent: str, slots: dict) -> list[str]:
    if intent in {"book", "quote", "availability", "multi"}:
        return [name for name in ("location", "pickup_date", "return_date") if not slots.get(name)]
    return []


def _ask(missing: list[str]) -> str:
    parts = [SLOT_LABELS.get(name, name) for name in missing]
    if len(parts) == 1:
        joined = parts[0]
    else:
        joined = ", ".join(parts[:-1]) + " and " + parts[-1]
    return f"{ASK_MISSING} {joined}."


_ARG_ALIASES = {
    "date_of_pickup": "pickup_date",
    "pickup": "pickup_date",
    "start_date": "pickup_date",
    "from_date": "pickup_date",
    "date_of_return": "return_date",
    "dropoff_date": "return_date",
    "return": "return_date",
    "end_date": "return_date",
    "to_date": "return_date",
}


def _coerce_action_input(name: str, args, slots: dict, db) -> dict:
    raw = args if isinstance(args, dict) else {}
    clean: dict = {}
    for key, value in raw.items():
        clean[_ARG_ALIASES.get(str(key), str(key))] = value
    if name in {"get_quote", "make_reservation", "check_availability"}:
        for slot in ("pickup_date", "return_date", "location", "car_class"):
            if not clean.get(slot) and slots.get(slot):
                clean[slot] = slots[slot]
    if clean.get("car_class"):
        clean["car_class"] = str(clean["car_class"]).strip().lower()
    if clean.get("car_id"):
        clean["car_id"] = resolve_car_id(db, str(clean["car_id"]).strip())
    return clean


def _cars_line(observations: list[dict]) -> str:
    for item in reversed(observations):
        if item.get("tool") == "check_availability" and item.get("ok"):
            cars = (item.get("data") or {}).get("cars") or []
            if not cars:
                return "CARS: none"
            bits = []
            for car in cars:
                flag = " quote_blocked" if car.get("quote_blocked") else ""
                bits.append(f"{car['car_id']} {car.get('model_name', '')} INR {car.get('daily_rate_inr', '')}{flag}")
            return "CARS: " + "; ".join(bits)
    return "CARS: none yet. Call check_availability first."


def _find_quote(observations: list[dict], car_id: str) -> dict | None:
    for item in reversed(observations):
        data = item.get("data") or {}
        if item.get("tool") == "get_quote" and item.get("ok") and data.get("car_id") == car_id:
            return data
    return None


def _format_availability(result: dict) -> str:
    if not result.get("ok"):
        return f"{COULD_NOT}. {result.get('error_message')} {NOTHING_BOOKED}."
    return _format_cars((result.get("data") or {}).get("cars") or [])


def _format_availability_from(observations: list[dict]) -> str:
    for item in reversed(observations):
        if item.get("tool") == "check_availability" and item.get("ok"):
            return _format_cars((item.get("data") or {}).get("cars") or [])
    return ""


def _format_cars(cars: list[dict]) -> str:
    if not cars:
        return f"{NO_CARS}. {NOTHING_BOOKED}."
    lines = [AVAIL_HEADER]
    for car in cars:
        lines.append(
            f"- {car['car_id']} {car['model_name']} {car['car_class']} {car['location']} INR {car['daily_rate_inr']}/day"
        )
    return "\n".join(lines)


def _format_list(result: dict) -> str:
    rows = (result.get("data") or {}).get("reservations") or []
    if not rows:
        return "You have no rentals on this account."
    lines = ["Your rentals:"]
    for row in rows:
        lines.append(
            f"- {row['reservation_id']} {row['status']} {row['car_class']} {row['location']} {row['pickup_date']} to {row['return_date']}"
        )
    return "\n".join(lines)


def _render_known(intent: str, observations: list[dict]) -> str:
    errors = [item for item in observations if not item.get("ok")]
    quotes = [item for item in observations if item.get("tool") == "get_quote" and item.get("ok")]
    avail = [item for item in observations if item.get("tool") == "check_availability" and item.get("ok")]
    if intent == "quote" and quotes:
        data = quotes[-1]["data"]
        return (
            f"{QUOTE_HEADER} {data['model_name']} ({data['car_id']}) for {data['days']} days is INR {data['total_inr']}. "
            f"{NOTHING_BOOKED}."
        )
    if intent in {"availability", "multi"} and avail:
        return _format_cars((avail[-1].get("data") or {}).get("cars") or [])
    if errors:
        message = errors[-1].get("error_message") or "The tool failed."
        tail = NOTHING_CANCELLED if intent == "cancel" else NOTHING_BOOKED
        if message == NOT_OWNER:
            return f"{COULD_NOT}. {NOT_OWNER}. {tail}."
        return f"{COULD_NOT}. {message} {tail}."
    return ""


def _pure(text: str) -> bool:
    tokens = [tok for tok in text.lower().replace(".", " ").split() if tok]
    return len(tokens) <= 3
