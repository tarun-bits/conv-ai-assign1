"""Check structured model output before it is used, then recover."""

from __future__ import annotations

import json
from datetime import date

from servicemate.config import CAR_CLASSES, LOCATIONS

INTENTS = {
    "book", "cancel", "availability", "quote", "list", "faq", "recall",
    "forget", "preference", "multi", "out_of_scope", "greeting", "unknown",
}

FORMAT_KEYS = ("intent", "slots", "missing_slots", "confidence")


def parse_json_object(text: str) -> dict | None:
    if not text:
        return None
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:]
    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(candidate[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def _prepare_slots(slots: dict) -> None:
    car = slots.get("car_class")
    if isinstance(car, str):
        token = car.strip().lower()
        if token.endswith("s") and token[:-1] in CAR_CLASSES:
            token = token[:-1]
        slots["car_class"] = token
    location = slots.get("location")
    if isinstance(location, str):
        for city in LOCATIONS:
            if location.strip().casefold() == city.casefold():
                slots["location"] = city
                break


def check_extract(obj: dict, session_date: date) -> list[str]:
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["output is not an object"]
    if isinstance(obj.get("slots"), dict):
        _prepare_slots(obj["slots"])
    for key in FORMAT_KEYS:
        if key not in obj:
            errors.append(f"missing {key}")
    intent = obj.get("intent")
    if intent not in INTENTS:
        errors.append("intent not allowed")
    slots = obj.get("slots")
    if slots is None:
        slots = {}
    if not isinstance(slots, dict):
        errors.append("slots must be an object")
        slots = {}
    for key in ("pickup_date", "return_date"):
        value = slots.get(key)
        if value:
            try:
                date.fromisoformat(str(value))
            except ValueError:
                errors.append(f"{key} is not ISO")
    pickup = slots.get("pickup_date")
    ret = slots.get("return_date")
    if pickup and ret:
        try:
            start = date.fromisoformat(str(pickup))
            end = date.fromisoformat(str(ret))
            if end <= start:
                errors.append("business:return_before_pickup")
            if start < session_date:
                errors.append("business:pickup_in_past")
        except ValueError:
            pass
    car_class = slots.get("car_class")
    if car_class and car_class not in CAR_CLASSES:
        errors.append("car class not allowed")
    location = slots.get("location")
    if location and location not in LOCATIONS:
        errors.append("location not served")
    confidence = obj.get("confidence")
    if not isinstance(confidence, (int, float)):
        errors.append("confidence must be a number")
    elif not 0 <= float(confidence) <= 1:
        errors.append("confidence out of range")
    missing = obj.get("missing_slots")
    if missing is not None and not isinstance(missing, list):
        errors.append("missing_slots must be a list")
    return errors


def is_business(error: str) -> bool:
    return error.startswith("business:")


def _slot_acceptable(key: str, value) -> bool:
    if value is None or value == "":
        return False
    text = str(value)
    if key in {"pickup_date", "return_date"}:
        try:
            date.fromisoformat(text)
        except ValueError:
            return False
        return True
    if key == "car_class":
        return text in CAR_CLASSES
    if key == "location":
        return text in LOCATIONS
    if key == "reservation_id":
        return text.startswith("RES")
    return True


def merge_understanding(model_obj: dict | None, code_obj: dict) -> dict:
    """Use the model JSON when it passes the checks. The code canonicalizer fills gaps."""
    slots = dict(code_obj.get("slots") or {})
    intent = code_obj.get("intent", "unknown")
    subintents = list(code_obj.get("subintents") or [])
    confidence = code_obj.get("confidence", 0.4)
    if model_obj:
        model_intent = model_obj.get("intent")
        if model_intent in INTENTS and model_intent != "unknown":
            intent = model_intent
        if isinstance(model_obj.get("subintents"), list) and model_obj["subintents"]:
            subintents = list(model_obj["subintents"])
        model_slots = model_obj.get("slots") if isinstance(model_obj.get("slots"), dict) else {}
        for key, value in model_slots.items():
            if key in {"pickup_date", "return_date"} and slots.get(key):
                continue
            if _slot_acceptable(key, value):
                slots[key] = str(value) if key != "confidence" else value
        if isinstance(model_obj.get("confidence"), (int, float)):
            confidence = float(model_obj["confidence"])
    missing = [name for name in ("location", "pickup_date", "return_date") if intent in {"book", "quote", "availability", "multi"} and not slots.get(name)]
    return {
        "intent": intent,
        "subintents": subintents,
        "slots": slots,
        "missing_slots": missing,
        "language": code_obj.get("language", "en"),
        "mix_ratio": code_obj.get("mix_ratio", 0),
        "confidence": confidence,
        "yes_no": code_obj.get("yes_no"),
    }
