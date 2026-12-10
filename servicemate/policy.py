"""Non-adaptive baseline plans.

The live ReAct planner is the local language model. This module is the
simpler baseline: it chooses every tool before it sees a result.
"""

from __future__ import annotations

# Cheapest car id per city and class, chosen without looking at tool results.
# CAR-BLR-S1 is the cheap SUV and its quote is blocked, so a plan that
# guesses it cannot adapt when the quote fails.
STATIC_GUESSES = {
    ("Bengaluru", "economy"): "CAR-BLR-E1",
    ("Bengaluru", "sedan"): "CAR-BLR-D1",
    ("Bengaluru", "suv"): "CAR-BLR-S1",
    ("Bengaluru", "luxury"): "CAR-BLR-L1",
    ("Delhi", "economy"): "CAR-DEL-E1",
    ("Delhi", "suv"): "CAR-DEL-S1",
    ("Mumbai", "suv"): "CAR-MUM-S1",
    ("Hyderabad", "sedan"): "CAR-HYD-D1",
}


def _sig(tool: str, payload: dict) -> str:
    car = payload.get("car_id") or ""
    res = payload.get("reservation_id") or ""
    return f"{tool}:{car}:{res}"


def decide_next(payload: dict) -> dict:
    intent = payload.get("intent") or "unknown"
    slots = payload.get("slots") or {}
    obs = payload.get("observations") or []
    failed = set(payload.get("failed_signatures") or [])

    def ok_obs(tool: str) -> dict | None:
        for item in reversed(obs):
            if item.get("tool") == tool and item.get("ok"):
                return item
        return None

    failed_cars = set()
    for item in obs:
        if item.get("tool") == "get_quote" and not item.get("ok"):
            car_id = (item.get("data") or {}).get("car_id")
            if car_id:
                failed_cars.add(car_id)
    for sig in failed:
        parts = sig.split(":")
        if len(parts) >= 2 and parts[0] == "get_quote" and parts[1]:
            failed_cars.add(parts[1])

    if intent in {"book", "quote"}:
        if ok_obs("check_availability") is None:
            return _act(
                "check_availability",
                {
                    "location": slots.get("location"),
                    "pickup_date": slots.get("pickup_date"),
                    "return_date": slots.get("return_date"),
                    "car_class": slots.get("car_class"),
                },
                "Check which cars are free before quoting.",
            )
        cars = (ok_obs("check_availability").get("data") or {}).get("cars") or []
        if not cars:
            return _say("No cars matched that request.")
        quoted = {}
        for item in obs:
            if item.get("tool") == "get_quote" and item.get("ok"):
                data = item.get("data") or {}
                quoted[data.get("car_id")] = data
        pending = [
            car for car in sorted(cars, key=lambda car: car["daily_rate_inr"])
            if car["car_id"] not in quoted and car["car_id"] not in failed_cars
        ]
        # Cars are sorted by daily rate, so the first quote that works is the
        # cheapest. Stop quoting there instead of pricing every car.
        if pending and not quoted:
            car = pending[0]
            signature = _sig("get_quote", {"car_id": car["car_id"]})
            if signature in failed:
                return _say("I could not price a car for that request.")
            return _act(
                "get_quote",
                {
                    "car_id": car["car_id"],
                    "pickup_date": slots.get("pickup_date"),
                    "return_date": slots.get("return_date"),
                },
                "Price the cheapest car that can still be quoted.",
            )
        if not quoted:
            blocked = [car for car in cars if car["car_id"] not in failed_cars]
            if blocked:
                car = sorted(blocked, key=lambda item: item["daily_rate_inr"])[0]
                return _act(
                    "get_quote",
                    {
                        "car_id": car["car_id"],
                        "pickup_date": slots.get("pickup_date"),
                        "return_date": slots.get("return_date"),
                    },
                    "Try a quote and adapt if this car cannot be priced.",
                )
            return _say("I could not price a car for that request.")
        if intent == "quote":
            return _say("Quote ready.")
        best = min(quoted.values(), key=lambda item: item["total_inr"])
        return _act(
            "make_reservation",
            {
                "car_id": best["car_id"],
                "pickup_date": best["pickup_date"],
                "return_date": best["return_date"],
            },
            "Ask the customer to confirm this car before booking.",
        )

    if intent == "cancel" or (intent == "multi" and "cancel" in (payload.get("subintents") or [])):
        if intent == "multi" and ok_obs("check_availability") is None and slots.get("location"):
            return _act(
                "check_availability",
                {
                    "location": slots.get("location"),
                    "pickup_date": slots.get("pickup_date"),
                    "return_date": slots.get("return_date"),
                    "car_class": slots.get("car_class"),
                },
                "Answer the availability part first.",
            )
        reservation_id = slots.get("reservation_id")
        if reservation_id and ok_obs("get_reservation") is None and not _failed_tool(obs, "get_reservation"):
            return _act("get_reservation", {"reservation_id": reservation_id}, "Load that reservation for this customer.")
        if not reservation_id and ok_obs("list_reservations") is None:
            return _act("list_reservations", {}, "Find which confirmed rental can be cancelled.")
        if _failed_tool(obs, "get_reservation"):
            return _say("I could not cancel that reservation.")
        if not reservation_id:
            listed = (ok_obs("list_reservations").get("data") or {}).get("reservations") or []
            confirmed = [item for item in listed if item["status"] == "confirmed"]
            if len(confirmed) == 1:
                reservation_id = confirmed[0]["reservation_id"]
            elif len(confirmed) == 0:
                return _say("There is nothing to cancel.")
            else:
                return _say("Ask which reservation.")
        return _act("cancel_reservation", {"reservation_id": reservation_id}, "Ask the customer to confirm the cancellation.")

    if intent == "availability":
        if ok_obs("check_availability") is None:
            return _act(
                "check_availability",
                {
                    "location": slots.get("location"),
                    "pickup_date": slots.get("pickup_date"),
                    "return_date": slots.get("return_date"),
                    "car_class": slots.get("car_class"),
                },
                "Look up free cars.",
            )
        return _say("Availability ready.")

    if intent == "list":
        if ok_obs("list_reservations") is None:
            return _act("list_reservations", {}, "List this customer's rentals.")
        return _say("List ready.")

    if intent == "faq":
        return _say("Answer from the desk policy, no tool.")
    return _say("Ask a clarifying question or refuse if this is outside car rental.")


def baseline_plan(intent: str, slots: dict) -> list[dict]:
    """One shot plan. Later steps do not change when an earlier tool fails."""
    location = slots.get("location")
    car_class = slots.get("car_class") or "economy"
    guess = STATIC_GUESSES.get((location, car_class), "")
    if intent == "book":
        steps = [
            {
                "action": "check_availability",
                "action_input": {
                    "location": location,
                    "pickup_date": slots.get("pickup_date"),
                    "return_date": slots.get("return_date"),
                    "car_class": slots.get("car_class"),
                },
                "thought": "Baseline checks availability then quotes the guessed car.",
            },
            {
                "action": "get_quote",
                "action_input": {
                    "car_id": guess,
                    "pickup_date": slots.get("pickup_date"),
                    "return_date": slots.get("return_date"),
                },
                "thought": "Quote the car chosen before seeing which quote works.",
            },
        ]
        if guess:
            steps.append(
                {
                    "action": "make_reservation",
                    "action_input": {
                        "car_id": guess,
                        "pickup_date": slots.get("pickup_date"),
                        "return_date": slots.get("return_date"),
                    },
                    "thought": "Book that same guessed car.",
                }
            )
        return steps
    if intent == "cancel":
        if slots.get("reservation_id"):
            return [
                {
                    "action": "get_reservation",
                    "action_input": {"reservation_id": slots.get("reservation_id")},
                    "thought": "Load the reservation.",
                },
                {
                    "action": "cancel_reservation",
                    "action_input": {"reservation_id": slots.get("reservation_id")},
                    "thought": "Cancel it without replanning.",
                },
            ]
        return [{"action": "list_reservations", "action_input": {}, "thought": "List rentals."}]
    if intent == "availability":
        return [
            {
                "action": "check_availability",
                "action_input": {
                    "location": location,
                    "pickup_date": slots.get("pickup_date"),
                    "return_date": slots.get("return_date"),
                    "car_class": slots.get("car_class"),
                },
                "thought": "Single lookup.",
            }
        ]
    return [{"action": "respond", "action_input": {}, "thought": "No tool plan.", "reply": ""}]


def _act(name: str, payload: dict, thought: str) -> dict:
    return {"thought": thought, "action": name, "action_input": payload, "reply": ""}


def _say(text: str) -> dict:
    return {"thought": text, "action": "respond", "action_input": {}, "reply": text}


def _failed_tool(obs: list[dict], tool: str) -> bool:
    return any(item.get("tool") == tool and not item.get("ok") for item in obs)
