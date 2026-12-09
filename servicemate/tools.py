"""Car-rental tools. Mutating tools refuse to run unless the dialogue
manager sets confirmed=True after the customer agrees. The model cannot
set that flag: the gateway strips it and overwrites customer_id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from servicemate.db import Database, parse_date
from servicemate.phrases import (
    ALREADY,
    DATE_ORDER,
    LICENSE,
    NOT_OWNER,
    OVERLAP,
    PAST_DATE,
    RETURN_PAST,
    SAME_DAY,
)


@dataclass
class ToolResult:
    ok: bool
    tool: str
    data: dict = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None

    def as_dict(self) -> dict:
        payload = {"tool": self.tool, "ok": self.ok, "data": self.data}
        if self.error_code:
            payload["error_code"] = self.error_code
            payload["error_message"] = self.error_message
        return payload


def _dates_overlap(a_start: str, a_end: str, b_start: str, b_end: str) -> bool:
    return a_start < b_end and b_start < a_end


def booking_block_reason(
    db: Database,
    customer_id: str,
    car_id: str,
    pickup: str,
    ret: str,
    session_date: str,
) -> str | None:
    try:
        start = parse_date(pickup)
        end = parse_date(ret)
        today = parse_date(session_date)
    except ValueError:
        return "Those dates are not valid."
    if start < today:
        return PAST_DATE
    if end < today:
        return f"{RETURN_PAST} ({ret})"
    if end <= start:
        return DATE_ORDER
    car_id = resolve_car_id(db, car_id)
    car = db.car(car_id)
    if car is None:
        return "That car does not exist."
    if car["quote_blocked"]:
        return "A quote is not available for that car. Choose another car."
    customer = db.customer(customer_id)
    if customer is None:
        return "Unknown customer."
    if customer["license_valid_until"] < ret:
        return LICENSE
    rows = db.conn.execute(
        """
        SELECT reservation_id, car_id, pickup_date, return_date FROM reservations
        WHERE customer_id=? AND status='confirmed'
        """,
        (customer_id,),
    ).fetchall()
    for row in rows:
        if _dates_overlap(pickup, ret, row["pickup_date"], row["return_date"]):
            return OVERLAP
    taken = db.conn.execute(
        """
        SELECT reservation_id FROM reservations
        WHERE car_id=? AND status='confirmed'
        """,
        (car_id,),
    ).fetchall()
    for row in taken:
        full = db.conn.execute(
            "SELECT pickup_date, return_date FROM reservations WHERE reservation_id=?",
            (row["reservation_id"],),
        ).fetchone()
        if _dates_overlap(pickup, ret, full["pickup_date"], full["return_date"]):
            return "That car is already reserved for those dates."
    return None


def check_availability(db: Database, location: str, pickup: str, ret: str, car_class: str | None = None) -> ToolResult:
    if not location or not pickup or not ret:
        return ToolResult(False, "check_availability", error_code="missing_input", error_message="location and dates are required")
    try:
        if parse_date(ret) <= parse_date(pickup):
            return ToolResult(False, "check_availability", error_code="bad_dates", error_message=DATE_ORDER)
    except ValueError:
        return ToolResult(False, "check_availability", error_code="bad_dates", error_message="Those dates are not valid.")
    rows = db.conn.execute(
        "SELECT * FROM cars WHERE location=? ORDER BY daily_rate_inr",
        (location,),
    ).fetchall()
    cars = []
    for car in rows:
        if car_class and car["car_class"] != car_class:
            continue
        clash = db.conn.execute(
            """
            SELECT pickup_date, return_date FROM reservations
            WHERE car_id=? AND status='confirmed'
            """,
            (car["car_id"],),
        ).fetchall()
        busy = any(_dates_overlap(pickup, ret, item["pickup_date"], item["return_date"]) for item in clash)
        if busy:
            continue
        cars.append(
            {
                "car_id": car["car_id"],
                "car_class": car["car_class"],
                "location": car["location"],
                "model_name": car["model_name"],
                "daily_rate_inr": car["daily_rate_inr"],
                "quote_blocked": bool(car["quote_blocked"]),
            }
        )
    return ToolResult(True, "check_availability", {"cars": cars, "location": location, "pickup_date": pickup, "return_date": ret})


def resolve_car_id(db: Database, car_id: str) -> str:
    text = (car_id or "").strip()
    if not text or db.car(text) is not None:
        return text
    folded = text.casefold()
    for row in db.conn.execute("SELECT car_id FROM cars"):
        if row["car_id"].casefold() == folded:
            return row["car_id"]
    return text


def get_quote(db: Database, car_id: str, pickup: str, ret: str) -> ToolResult:
    car_id = resolve_car_id(db, car_id)
    car = db.car(car_id)
    if car is None:
        return ToolResult(False, "get_quote", {"car_id": car_id}, "unknown_car", "That car does not exist.")
    if car["quote_blocked"]:
        return ToolResult(
            False,
            "get_quote",
            {"car_id": car_id},
            "quote_unavailable",
            "A quote is not available for that car. Choose another car.",
        )
    try:
        days = (parse_date(ret) - parse_date(pickup)).days
    except ValueError:
        return ToolResult(False, "get_quote", {"car_id": car_id}, "bad_dates", "Those dates are not valid.")
    if days < 1:
        return ToolResult(False, "get_quote", {"car_id": car_id}, "bad_dates", DATE_ORDER)
    total = days * int(car["daily_rate_inr"])
    return ToolResult(
        True,
        "get_quote",
        {
            "car_id": car["car_id"],
            "model_name": car["model_name"],
            "car_class": car["car_class"],
            "location": car["location"],
            "daily_rate_inr": car["daily_rate_inr"],
            "days": days,
            "total_inr": total,
            "pickup_date": pickup,
            "return_date": ret,
        },
    )


def make_reservation(
    db: Database,
    customer_id: str,
    car_id: str,
    pickup: str,
    ret: str,
    confirmation_token: str,
    session_date: str,
) -> ToolResult:
    if not confirmation_token:
        return ToolResult(False, "make_reservation", error_code="missing_token", error_message="Missing confirmation token.")
    existing = db.conn.execute(
        "SELECT * FROM reservations WHERE confirmation_token=?",
        (confirmation_token,),
    ).fetchone()
    if existing is not None:
        return ToolResult(
            True,
            "make_reservation",
            _reservation_payload(db, existing, duplicate=True),
        )
    car_id = resolve_car_id(db, car_id)
    reason = booking_block_reason(db, customer_id, car_id, pickup, ret, session_date)
    if reason:
        code = "business_rule"
        if reason == LICENSE:
            code = "license_expired"
        elif reason == OVERLAP:
            code = "overlapping_reservation"
        return ToolResult(False, "make_reservation", {"car_id": car_id}, code, reason)
    quote = get_quote(db, car_id, pickup, ret)
    if not quote.ok:
        return ToolResult(False, "make_reservation", quote.data, quote.error_code, quote.error_message)
    fingerprint = f"{customer_id}|{car_id}|{pickup}|{ret}"
    duplicate = db.conn.execute(
        "SELECT * FROM reservations WHERE fingerprint=? AND status='confirmed'",
        (fingerprint,),
    ).fetchone()
    if duplicate is not None:
        return ToolResult(True, "make_reservation", _reservation_payload(db, duplicate, duplicate=True))
    reservation_id = db.next_reservation_id()
    db.conn.execute(
        """
        INSERT INTO reservations
        (reservation_id, customer_id, car_id, pickup_date, return_date, status,
         total_inr, confirmation_token, fingerprint, created_on)
        VALUES (?,?,?,?,?,'confirmed',?,?,?,?)
        """,
        (
            reservation_id,
            customer_id,
            car_id,
            pickup,
            ret,
            quote.data["total_inr"],
            confirmation_token,
            fingerprint,
            session_date,
        ),
    )
    db.conn.commit()
    row = db.conn.execute(
        "SELECT * FROM reservations WHERE reservation_id=?",
        (reservation_id,),
    ).fetchone()
    return ToolResult(True, "make_reservation", _reservation_payload(db, row, duplicate=False))


def cancel_reservation(
    db: Database,
    customer_id: str,
    reservation_id: str,
    confirmation_token: str,
    session_date: str,
) -> ToolResult:
    row = db.conn.execute(
        "SELECT * FROM reservations WHERE reservation_id=?",
        (reservation_id,),
    ).fetchone()
    if row is None:
        return ToolResult(False, "cancel_reservation", error_code="not_found", error_message="That reservation does not exist.")
    if row["customer_id"] != customer_id:
        return ToolResult(False, "cancel_reservation", error_code="not_owner", error_message=NOT_OWNER)
    if row["status"] == "cancelled":
        return ToolResult(
            True,
            "cancel_reservation",
            {"reservation_id": reservation_id, "status": "cancelled", "duplicate": True},
        )
    if row["pickup_date"] == session_date:
        return ToolResult(False, "cancel_reservation", error_code="same_day", error_message=SAME_DAY)
    if row["status"] != "confirmed":
        return ToolResult(
            False,
            "cancel_reservation",
            error_code="not_confirmed",
            error_message="Only a confirmed reservation can be cancelled.",
        )
    db.conn.execute(
        "UPDATE reservations SET status='cancelled' WHERE reservation_id=?",
        (reservation_id,),
    )
    db.conn.commit()
    return ToolResult(
        True,
        "cancel_reservation",
        {"reservation_id": reservation_id, "status": "cancelled", "duplicate": False, "token": confirmation_token},
    )


def list_reservations(db: Database, customer_id: str) -> ToolResult:
    rows = db.conn.execute(
        """
        SELECT r.*, c.model_name, c.car_class, c.location
        FROM reservations r JOIN cars c ON c.car_id=r.car_id
        WHERE r.customer_id=? ORDER BY r.pickup_date
        """,
        (customer_id,),
    ).fetchall()
    items = [
        {
            "reservation_id": row["reservation_id"],
            "status": row["status"],
            "car_id": row["car_id"],
            "model_name": row["model_name"],
            "car_class": row["car_class"],
            "location": row["location"],
            "pickup_date": row["pickup_date"],
            "return_date": row["return_date"],
            "total_inr": row["total_inr"],
        }
        for row in rows
    ]
    return ToolResult(True, "list_reservations", {"reservations": items})


def get_reservation(db: Database, customer_id: str, reservation_id: str) -> ToolResult:
    row = db.conn.execute(
        """
        SELECT r.*, c.model_name, c.car_class, c.location
        FROM reservations r JOIN cars c ON c.car_id=r.car_id
        WHERE r.reservation_id=?
        """,
        (reservation_id,),
    ).fetchone()
    if row is None:
        return ToolResult(False, "get_reservation", error_code="not_found", error_message="That reservation does not exist.")
    if row["customer_id"] != customer_id:
        return ToolResult(False, "get_reservation", error_code="not_owner", error_message=NOT_OWNER)
    return ToolResult(
        True,
        "get_reservation",
        {
            "reservation_id": row["reservation_id"],
            "status": row["status"],
            "car_id": row["car_id"],
            "model_name": row["model_name"],
            "car_class": row["car_class"],
            "location": row["location"],
            "pickup_date": row["pickup_date"],
            "return_date": row["return_date"],
            "total_inr": row["total_inr"],
        },
    )


def _reservation_payload(db: Database, row, *, duplicate: bool) -> dict:
    car = db.car(row["car_id"])
    return {
        "reservation_id": row["reservation_id"],
        "status": row["status"],
        "car_id": row["car_id"],
        "model_name": car["model_name"] if car else "",
        "car_class": car["car_class"] if car else "",
        "location": car["location"] if car else "",
        "pickup_date": row["pickup_date"],
        "return_date": row["return_date"],
        "total_inr": row["total_inr"],
        "duplicate": duplicate,
        "note": ALREADY if duplicate else "",
    }


class ToolGateway:
    """Validate inputs, force the session customer, and require confirmation."""

    def __init__(self, db: Database, customer_id: str, session_date: str):
        self.db = db
        self.customer_id = customer_id
        self.session_date = session_date

    def call(self, name: str, args: dict, *, confirmed: bool = False) -> ToolResult:
        clean = {key: value for key, value in (args or {}).items() if key != "confirmed"}
        clean.pop("customer_id", None)
        try:
            if name == "check_availability":
                return check_availability(
                    self.db,
                    clean.get("location", ""),
                    clean.get("pickup_date", ""),
                    clean.get("return_date", ""),
                    clean.get("car_class") or None,
                )
            if name == "get_quote":
                return get_quote(self.db, clean.get("car_id", ""), clean.get("pickup_date", ""), clean.get("return_date", ""))
            if name == "list_reservations":
                return list_reservations(self.db, self.customer_id)
            if name == "get_reservation":
                return get_reservation(self.db, self.customer_id, clean.get("reservation_id", ""))
            if name in {"make_reservation", "cancel_reservation"} and not confirmed:
                return ToolResult(
                    False,
                    name,
                    error_code="confirmation_required",
                    error_message="The customer has not confirmed this change.",
                )
            if name == "make_reservation":
                return make_reservation(
                    self.db,
                    self.customer_id,
                    clean.get("car_id", ""),
                    clean.get("pickup_date", ""),
                    clean.get("return_date", ""),
                    clean.get("confirmation_token", ""),
                    self.session_date,
                )
            if name == "cancel_reservation":
                return cancel_reservation(
                    self.db,
                    self.customer_id,
                    clean.get("reservation_id", ""),
                    clean.get("confirmation_token", ""),
                    self.session_date,
                )
            return ToolResult(False, name or "unknown", error_code="unknown_tool", error_message="That tool does not exist.")
        except Exception as exc:  # tool boundary: never pretend the call worked
            return ToolResult(False, name, error_code="tool_exception", error_message=str(exc))
