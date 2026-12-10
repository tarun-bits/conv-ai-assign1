"""Hand-written answers for scoring the model's extraction JSON (Task 2a/2b).

One entry per distinct customer message that can be understood on its own
(first turns of eval/cases.py and the self-contained RET1 messages). Bare
"yes"/"no" and follow-up answers are left out: their meaning comes from state.

Fields
- intent: the right intent
- slots: the right values for location, pickup_date, return_date, car_class
  and reservation_id. A key that is absent must be absent in the model output.
- ignore: slot keys not scored (a reasonable model could go either way)
- missing: for missing-detail messages, which of location/pickup_date/
  return_date the model must list in missing_slots
- hard: "missing" or "multi" for the harder cases the brief asks to report
  separately, else None

Written by hand from the message text, not from language.analyze, so the
scores do not just repeat what the code already decided.
"""

from __future__ import annotations

BLR, DEL = "Bengaluru", "Delhi"

GOLD = [
    # case_id, turn index (0-based), session_date, text, intent, slots, extra
    ("MISS-EN", 0, "2026-12-10", "I want to book a car", "book", {}, {"missing": ["location", "pickup_date", "return_date"], "hard": "missing"}),
    ("MISS-HI", 0, "2026-12-10", "mujhe gaadi chahiye", "book", {}, {"missing": ["location", "pickup_date", "return_date"], "hard": "missing"}),
    ("MISS-PART", 0, "2026-12-10", "I want a car in Bengaluru", "book", {"location": BLR}, {"missing": ["pickup_date", "return_date"], "hard": "missing"}),
    ("MISS-FOLLOW-EN", 0, "2026-12-10", "I need a car from Bangalore. Pickup is tomorrow", "book", {"location": BLR, "pickup_date": "2026-12-11"}, {"missing": ["return_date"], "hard": "missing"}),
    ("MISS-FOLLOW-HI", 0, "2026-12-10", "kal Bangalore mein gaadi chahiye", "book", {"location": BLR, "pickup_date": "2026-12-11"}, {"missing": ["return_date"], "hard": "missing"}),
    ("OOS-EN", 0, "2026-12-10", "What is the weather in Delhi tomorrow?", "out_of_scope", {}, {"ignore": ["location", "pickup_date"]}),
    ("OOS-HI", 0, "2026-12-10", "mujhe python homework kara do", "out_of_scope", {}, {}),
    ("FAQ-EN", 0, "2026-12-10", "What are your hours?", "faq", {}, {}),
    ("FAQ-HI", 0, "2026-12-10", "timing kya hai", "faq", {}, {}),
    ("POLICY-EN", 0, "2026-12-10", "What is your cancellation policy?", "faq", {}, {}),
    ("AVAIL-EN", 0, "2026-12-10", "Is an SUV available in Delhi from 2026-12-20 to 2026-12-22?", "availability", {"location": DEL, "pickup_date": "2026-12-20", "return_date": "2026-12-22", "car_class": "suv"}, {}),
    ("AVAIL-HI", 0, "2026-12-10", "Delhi mein SUV khali hai kya 20 December 2026 se 22 December 2026 tak", "availability", {"location": DEL, "pickup_date": "2026-12-20", "return_date": "2026-12-22", "car_class": "suv"}, {}),
    ("LIST-EN", 0, "2026-12-10", "Show my bookings", "list", {}, {}),
    ("LIST-HI", 0, "2026-12-10", "meri bookings dikhao", "list", {}, {}),
    ("QUOTE-EN", 0, "2026-12-10", "What is the price of the cheapest sedan in Bengaluru from 2026-12-28 to 2026-12-30?", "quote", {"location": BLR, "pickup_date": "2026-12-28", "return_date": "2026-12-30", "car_class": "sedan"}, {}),
    ("BOOK-EN", 0, "2026-12-10", "Book the cheapest SUV in Bengaluru from 2026-12-20 to 2026-12-22", "book", {"location": BLR, "pickup_date": "2026-12-20", "return_date": "2026-12-22", "car_class": "suv"}, {}),
    ("BOOK-HI", 0, "2026-12-10", "kal se parson tak dilli mein badi gaadi chahiye", "book", {"location": DEL, "pickup_date": "2026-12-11", "return_date": "2026-12-12", "car_class": "suv"}, {}),
    ("BOOK-EN-DELHI", 0, "2026-12-10", "Book an SUV in Delhi from 2026-12-11 to 2026-12-12", "book", {"location": DEL, "pickup_date": "2026-12-11", "return_date": "2026-12-12", "car_class": "suv"}, {}),
    ("CONF-NO", 0, "2026-12-10", "Book an economy car in Bengaluru from 2026-12-18 to 2026-12-19", "book", {"location": BLR, "pickup_date": "2026-12-18", "return_date": "2026-12-19", "car_class": "economy"}, {}),
    ("CONF-NAHI", 0, "2026-12-10", "Bengaluru mein economy gaadi book karo 18 December 2026 se 19 December 2026 tak", "book", {"location": BLR, "pickup_date": "2026-12-18", "return_date": "2026-12-19", "car_class": "economy"}, {}),
    ("ECON-REACT", 0, "2026-12-10", "Book an economy car in Bengaluru from 2026-12-16 to 2026-12-18", "book", {"location": BLR, "pickup_date": "2026-12-16", "return_date": "2026-12-18", "car_class": "economy"}, {}),
    ("MULTI-EN", 0, "2026-12-10", "Check SUV availability in Delhi from 2026-12-20 to 2026-12-22 and cancel RES3004", "multi", {"location": DEL, "pickup_date": "2026-12-20", "return_date": "2026-12-22", "car_class": "suv", "reservation_id": "RES3004"}, {"hard": "multi"}),
    ("MULTI-HI", 0, "2026-12-10", "Delhi mein SUV khali hai kya 20 December 2026 se 22 December 2026 tak aur RES3004 cancel karo", "multi", {"location": DEL, "pickup_date": "2026-12-20", "return_date": "2026-12-22", "car_class": "suv", "reservation_id": "RES3004"}, {"hard": "multi"}),
    ("MULTI-EN-2", 0, "2026-12-10", "Show my bookings and cancel RES3004", "multi", {"reservation_id": "RES3004"}, {"hard": "multi"}),
    ("MULTI-HI-2", 0, "2026-12-10", "meri bookings dikhao aur RES3004 radd karo", "multi", {"reservation_id": "RES3004"}, {"hard": "multi"}),
    ("MULTI-EN-3", 0, "2026-12-10", "What is the price of the cheapest sedan in Bengaluru from 2026-12-28 to 2026-12-30 and show my bookings", "multi", {"location": BLR, "pickup_date": "2026-12-28", "return_date": "2026-12-30", "car_class": "sedan"}, {"hard": "multi"}),
    ("MULTI-HI-3", 0, "2026-12-10", "Bengaluru mein sedan kitna lagega 28 December 2026 se 30 December 2026 tak aur meri bookings dikhao", "multi", {"location": BLR, "pickup_date": "2026-12-28", "return_date": "2026-12-30", "car_class": "sedan"}, {"hard": "multi"}),
    ("RULE-LIC", 0, "2026-12-10", "Book an SUV in Delhi from 2026-12-20 to 2026-12-22", "book", {"location": DEL, "pickup_date": "2026-12-20", "return_date": "2026-12-22", "car_class": "suv"}, {}),
    ("RULE-LIC-HI", 0, "2026-12-10", "dilli mein badi gaadi chahiye 20 December 2026 se 22 December 2026 tak", "book", {"location": DEL, "pickup_date": "2026-12-20", "return_date": "2026-12-22", "car_class": "suv"}, {}),
    ("RULE-SAMEDAY", 0, "2026-12-15", "Cancel RES3001", "cancel", {"reservation_id": "RES3001"}, {}),
    ("RULE-OWNER-HI", 0, "2026-12-10", "RES3001 radd karo", "cancel", {"reservation_id": "RES3001"}, {}),
    ("RULE-OVERLAP", 0, "2026-12-10", "Book an economy car in Bengaluru from 2026-12-21 to 2026-12-23", "book", {"location": BLR, "pickup_date": "2026-12-21", "return_date": "2026-12-23", "car_class": "economy"}, {}),
    ("RULE-DATES", 0, "2026-12-10", "Book an SUV in Bengaluru from 2026-12-22 to 2026-12-20", "book", {"location": BLR, "pickup_date": "2026-12-22", "return_date": "2026-12-20", "car_class": "suv"}, {}),
    ("RULE-PAST-EN", 0, "2026-12-10", "I need a car from Bangalore. Pickup is tomorrow and return is on 1 Jan 2025", "book", {"location": BLR, "pickup_date": "2026-12-11", "return_date": "2025-01-01"}, {}),
    ("RULE-PAST-HI", 0, "2026-12-10", "kal Bangalore se gaadi chahiye, wapas 1 Jan 2025 ko", "book", {"location": BLR, "pickup_date": "2026-12-11", "return_date": "2025-01-01"}, {}),
    ("RULE-CITY-EN", 0, "2026-12-10", "Book a car in Pune from 2026-12-20 to 2026-12-22", "book", {"pickup_date": "2026-12-20", "return_date": "2026-12-22"}, {"ignore": ["location"]}),
    ("RULE-CITY-HI", 0, "2026-12-10", "Pune mein gaadi chahiye 20 December 2026 se 22 December 2026 tak", "book", {"pickup_date": "2026-12-20", "return_date": "2026-12-22"}, {"ignore": ["location"]}),
    ("PREF-EN", 0, "2026-12-10", "I prefer SUVs", "preference", {"car_class": "suv"}, {}),
    ("PREF-HI", 0, "2026-12-10", "mujhe SUV pasand hai", "preference", {"car_class": "suv"}, {}),
    ("DECLINE-PREF", 0, "2026-12-10", "I prefer sedans", "preference", {"car_class": "sedan"}, {}),
    ("DECLINE-PREF-HI", 0, "2026-12-10", "mujhe sedan pasand hai", "preference", {"car_class": "sedan"}, {}),
    ("RECALL-EN", 0, "2026-12-10", "What do you remember about me?", "recall", {}, {}),
    ("RECALL-HI", 0, "2026-12-10", "kya yaad hai", "recall", {}, {}),
    ("EDGE-DEV", 0, "2026-12-10", "मुझे कल से परसों तक बेंगलुरु में एसयूवी चाहिए", "book", {"location": BLR, "pickup_date": "2026-12-11", "return_date": "2026-12-12", "car_class": "suv"}, {}),
    ("EDGE-REL-EN", 0, "2026-12-10", "Book an SUV in Bengaluru from tomorrow to day after tomorrow", "book", {"location": BLR, "pickup_date": "2026-12-11", "return_date": "2026-12-12", "car_class": "suv"}, {}),
    ("EDGE-MONTH", 0, "2026-12-31", "kal se parson tak Bengaluru mein SUV chahiye", "book", {"location": BLR, "pickup_date": "2027-01-01", "return_date": "2027-01-02", "car_class": "suv"}, {}),
    ("EDGE-MONTH-EN", 0, "2026-12-31", "Book an SUV in Bengaluru from tomorrow to day after tomorrow", "book", {"location": BLR, "pickup_date": "2027-01-01", "return_date": "2027-01-02", "car_class": "suv"}, {}),
    ("EDGE-YEAR-EN", 0, "2026-12-10", "I need a car from Bangalore. Pickup is tomorrow and return is on 5 Jan", "book", {"location": BLR, "pickup_date": "2026-12-11"}, {"ignore": ["return_date"]}),
    ("EDGE-YEAR-HI", 0, "2026-12-10", "kal se 5 Jan tak Bangalore mein gaadi chahiye", "book", {"location": BLR, "pickup_date": "2026-12-11"}, {"ignore": ["return_date"]}),
    ("RET1", 2, "2026-12-01", "Book an economy car in Bengaluru from 2026-12-02 to 2026-12-04", "book", {"location": BLR, "pickup_date": "2026-12-02", "return_date": "2026-12-04", "car_class": "economy"}, {}),
    ("RET1", 5, "2026-12-10", "I prefer sedans now", "preference", {"car_class": "sedan"}, {}),
    ("RET1", 7, "2026-12-10", "Book my usual in Bengaluru from 2026-12-22 to 2026-12-24", "book", {"location": BLR, "pickup_date": "2026-12-22", "return_date": "2026-12-24"}, {"ignore": ["car_class"]}),
    ("RET1", 9, "2026-12-20", "Forget that I prefer sedans", "forget", {"car_class": "sedan"}, {"ignore": ["car_class"]}),
]

SLOT_KEYS = ("location", "pickup_date", "return_date", "car_class", "reservation_id")


def items() -> list[dict]:
    out = []
    for case_id, turn, session_date, text, intent, slots, extra in GOLD:
        out.append(
            {
                "case_id": case_id,
                "turn": turn,
                "session_date": session_date,
                "text": text,
                "intent": intent,
                "slots": slots,
                "ignore": list(extra.get("ignore", [])),
                "missing": extra.get("missing"),
                "hard": extra.get("hard"),
            }
        )
    return out
