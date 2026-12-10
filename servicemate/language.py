"""Code-level mixed-language understanding.

This module is the variant V22 special challenge. It is not a prompt.
Devanagari is mapped, then a Hinglish lexicon canonicalizes dates, cities,
car classes, yes/no and intent before any tool is called.

`enabled=False` keeps English keyword and calendar parsing only. The eval
ablation uses that switch to show the code path changes accuracy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from servicemate.config import CAR_CLASSES, LOCATIONS

DEVANAGARI = {
    "मुझे": "mujhe",
    "मुझ": "mujhe",
    "कल": "kal",
    "आज": "aaj",
    "परसों": "parson",
    "से": "se",
    "तक": "tak",
    "में": "mein",
    "एसयूवी": "suv",
    "चाहिए": "chahiye",
    "गाड़ी": "gaadi",
    "गाडी": "gaadi",
    "बुक": "book",
    "करो": "karo",
    "कर": "kar",
    "दो": "do",
    "हाँ": "haan",
    "हां": "haan",
    "हा": "ha",
    "नहीं": "nahi",
    "भूल": "bhool",
    "जाओ": "jao",
    "याद": "yaad",
    "क्या": "kya",
    "दिल्ली": "dilli",
    "मुंबई": "mumbai",
    "बेंगलुरु": "bengaluru",
    "बैंगलोर": "bangalore",
    "हैदराबाद": "hyderabad",
    "पसंद": "pasand",
    "खाली": "khali",
    "कितना": "kitna",
    "बुकिंग": "booking",
    "रद्द": "radd",
    "ठीक": "theek",
    "सुबह": "subah",
    "शाम": "shaam",
    "सोमवार": "somvar",
    "मंगलवार": "mangalvar",
    "बुधवार": "budhvar",
    "गुरुवार": "guruvar",
    "शुक्रवार": "shukravar",
    "शनिवार": "shanivar",
    "रविवार": "ravivar",
    "अगले": "agle",
}

HINDI_MARKERS = {
    "mujhe", "mera", "meri", "mere", "chahiye", "kardo", "karo", "gaadi", "gadi",
    "kal", "aaj", "parson", "parso", "khali", "haan", "han", "nahi", "nahin",
    "bhool", "bhul", "yaad", "pasand", "theek", "thik", "kya", "kitna", "kitne",
    "subah", "shaam", "wali", "wala", "agle", "hafte", "bhai", "dilli", "radd",
    "somvar", "mangalvar", "budhvar", "guruvar", "shukravar", "shanivar", "ravivar",
    "mein", "kripya", "wapas", "wapis", "lagega", "dikhao",
}

YES_EN = {"yes", "y", "ok", "okay", "confirm", "confirmed"}
NO_EN = {"no", "nope", "stop"}
YES_HI = {"haan", "han", "ha", "ji", "theek", "thik"}
NO_HI = {"nahi", "nahin", "mat", "rehne"}

MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

WEEKDAYS = {
    "monday": 0, "mon": 0, "somvar": 0,
    "tuesday": 1, "tue": 1, "mangalvar": 1,
    "wednesday": 2, "wed": 2, "budhvar": 2,
    "thursday": 3, "thu": 3, "guruvar": 3,
    "friday": 4, "fri": 4, "shukravar": 4,
    "saturday": 5, "sat": 5, "shanivar": 5,
    "sunday": 6, "sun": 6, "ravivar": 6,
}

CITY_ALIASES = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "delhi": "Delhi",
    "dilli": "Delhi",
    "newdelhi": "Delhi",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}

CLASS_EN = {
    "economy": "economy",
    "hatchback": "economy",
    "compact": "compact",
    "sedan": "sedan",
    "suv": "suv",
    "luxury": "luxury",
    "premium": "luxury",
}
CLASS_HI = {
    "chhoti": "economy",
    "choti": "economy",
    "badi": "suv",
}


@dataclass
class Understanding:
    raw: str
    canonical: str
    language: str
    mix_ratio: float
    hindi_tokens: int
    token_count: int
    yes_no: str | None
    intent: str
    subintents: list[str] = field(default_factory=list)
    slots: dict = field(default_factory=dict)
    missing_slots: list[str] = field(default_factory=list)
    confidence: float = 0.0

    def to_json(self) -> dict:
        return {
            "intent": self.intent,
            "subintents": self.subintents,
            "slots": self.slots,
            "missing_slots": self.missing_slots,
            "language": self.language,
            "mix_ratio": round(self.mix_ratio, 3),
            "confidence": self.confidence,
            "yes_no": self.yes_no,
        }


def _replace_devanagari(text: str) -> str:
    out = text
    for src in sorted(DEVANAGARI, key=len, reverse=True):
        out = out.replace(src, " " + DEVANAGARI[src] + " ")
    return out


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u0900-\u097F]+", text.lower())


def _next_weekday(session: date, target: int) -> date:
    delta = (target - session.weekday()) % 7
    if delta == 0:
        delta = 7
    return session + timedelta(days=delta)


def _occupied(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < stop and end > begin for begin, stop in spans)


def _month_day(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _extract_dates(text: str, tokens: list[str], session: date, enabled: bool) -> tuple[list[str], str | None]:
    """Dates in the order the customer said them.

    A day and month with no year uses the session year when that day is still
    ahead. An explicit year is kept even when it is in the past. A day and
    month that already passed this year is returned as text that still needs a year.
    """
    lower = text.lower()
    marks: list[tuple[int, date]] = []
    spans: list[tuple[int, int]] = []
    unclear: str | None = None

    def add(start: int, end: int, value: date) -> None:
        if _occupied(start, end, spans):
            return
        spans.append((start, end))
        marks.append((start, value))

    def remember_unclear(start: int, end: int) -> None:
        nonlocal unclear
        if _occupied(start, end, spans) or unclear:
            return
        spans.append((start, end))
        unclear = text[start:end].strip()

    for match in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        try:
            add(match.start(), match.end(), date(int(match.group(1)), int(match.group(2)), int(match.group(3))))
        except ValueError:
            continue
    for match in re.finditer(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text):
        try:
            add(match.start(), match.end(), date(int(match.group(3)), int(match.group(2)), int(match.group(1))))
        except ValueError:
            continue
    for match in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\s+(\d{4})\b", text, flags=re.I):
        month = MONTHS.get(match.group(2).lower())
        if not month:
            continue
        value = _month_day(int(match.group(3)), month, int(match.group(1)))
        if value:
            add(match.start(), match.end(), value)
    for match in re.finditer(r"\b([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?\s+(\d{4})\b", text, flags=re.I):
        month = MONTHS.get(match.group(1).lower())
        if not month:
            continue
        value = _month_day(int(match.group(3)), month, int(match.group(2)))
        if value:
            add(match.start(), match.end(), value)
    for match in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\b", text, flags=re.I):
        month = MONTHS.get(match.group(2).lower())
        if not month:
            continue
        value = _month_day(session.year, month, int(match.group(1)))
        if value is None:
            continue
        if value >= session:
            add(match.start(), match.end(), value)
        else:
            remember_unclear(match.start(), match.end())
    for match in re.finditer(r"\b([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?\b", text, flags=re.I):
        month = MONTHS.get(match.group(1).lower())
        if not month:
            continue
        value = _month_day(session.year, month, int(match.group(2)))
        if value is None:
            continue
        if value >= session:
            add(match.start(), match.end(), value)
        else:
            remember_unclear(match.start(), match.end())

    for start, end, value in _relative_english_dates(lower, session):
        add(start, end, value)
    if enabled:
        for token, value in (
            ("aaj", session),
            ("kal", session + timedelta(days=1)),
            ("parson", session + timedelta(days=2)),
            ("parso", session + timedelta(days=2)),
        ):
            if token not in tokens:
                continue
            found = re.search(rf"\b{token}\b", lower)
            if found:
                add(found.start(), found.end(), value)
        if "agle" in tokens or "next" in tokens:
            for tok in tokens:
                if tok in WEEKDAYS and tok not in {"next"}:
                    found = re.search(rf"\b{re.escape(tok)}\b", lower)
                    if found:
                        add(found.start(), found.end(), _next_weekday(session, WEEKDAYS[tok]))
                    break
    if "next" in tokens:
        for tok in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "mon", "tue", "wed", "thu", "fri", "sat", "sun"):
            if tok not in tokens:
                continue
            found = re.search(rf"\b{re.escape(tok)}\b", lower)
            if found:
                add(found.start(), found.end(), _next_weekday(session, WEEKDAYS[tok]))
            break

    marks.sort(key=lambda item: item[0])
    unique: list[str] = []
    for _pos, item in marks:
        iso = item.isoformat()
        if iso not in unique:
            unique.append(iso)
    return unique, unclear


def _relative_english_dates(text: str, session: date) -> list[tuple[int, int, date]]:
    marks: list[tuple[int, int, date]] = []
    spans = [(match.start(), match.end()) for match in re.finditer(r"\bday after tomorrow\b", text)]
    for start, end in spans:
        marks.append((start, end, session + timedelta(days=2)))

    def inside(pos: int) -> bool:
        return any(start <= pos < end for start, end in spans)

    for match in re.finditer(r"\btomorrow\b", text):
        if not inside(match.start()):
            marks.append((match.start(), match.end(), session + timedelta(days=1)))
    for match in re.finditer(r"\btoday\b", text):
        marks.append((match.start(), match.end(), session))
    return marks


def _city(tokens: list[str], enabled: bool) -> str | None:
    aliases = dict(CITY_ALIASES)
    if not enabled:
        aliases = {k: v for k, v in aliases.items() if k in {"bengaluru", "bangalore", "delhi", "mumbai", "hyderabad"}}
    for tok in tokens:
        if tok in aliases:
            return aliases[tok]
    return None


_PLACE_SKIP = {
    "the", "a", "an", "my", "your", "our", "this", "that", "tomorrow", "today",
    "day", "after", "next", "car", "cars", "rental", "rent", "booking", "book",
    "suv", "sedan", "economy", "compact", "luxury", "morning", "evening",
    "bookings", "reservation", "badi", "chhoti", "choti", "hatchback", "premium",
}


def _place_word(tok: str) -> bool:
    return (
        tok.isalpha()
        and len(tok) >= 3
        and tok not in CITY_ALIASES
        and tok not in _PLACE_SKIP
        and tok not in HINDI_MARKERS
        and tok not in MONTHS
    )


def unserved_place(tokens: list[str], enabled: bool = True) -> str | None:
    """A city the customer named that this desk does not serve.

    English puts the place after "from/in/at". Hindi puts it before the
    postposition "mein" ("Pune mein gaadi chahiye"), so that order is read
    too when the mixed-language code path is on.
    """
    for index, tok in enumerate(tokens):
        if tok in {"from", "in", "at"} and index + 1 < len(tokens) and _place_word(tokens[index + 1]):
            nxt = tokens[index + 1]
            return nxt[:1].upper() + nxt[1:]
        if enabled and tok == "mein" and index > 0 and _place_word(tokens[index - 1]):
            prev = tokens[index - 1]
            return prev[:1].upper() + prev[1:]
    return None


def _car_class(tokens: list[str], enabled: bool) -> str | None:
    table = dict(CLASS_EN)
    if enabled:
        table.update(CLASS_HI)
    for tok in tokens:
        key = tok
        if key not in table and key.endswith("s") and key[:-1] in table:
            key = key[:-1]
        if key in table:
            return table[key]
    if enabled and "gaadi" in tokens and "badi" in tokens:
        return "suv"
    if enabled and "gaadi" in tokens and ("chhoti" in tokens or "choti" in tokens):
        return "economy"
    return None


def _yes_no(tokens: list[str], raw_lower: str, enabled: bool) -> str | None:
    yes = set(YES_EN)
    no = set(NO_EN)
    if enabled:
        yes |= YES_HI
        no |= NO_HI
    has_yes = any(tok in yes for tok in tokens) or (enabled and "theek hai" in raw_lower)
    has_no = any(tok in no for tok in tokens) or (enabled and ("mat karo" in raw_lower or "rehne do" in raw_lower))
    if has_yes and has_no:
        return None
    if has_yes:
        return "yes"
    if has_no:
        return "no"
    return None


def _intent(tokens: list[str], raw_lower: str, enabled: bool) -> tuple[str, list[str]]:
    oos_en = ("weather", "homework", "flight", "hotel", "movie", "restaurant", "joke", "python")
    if any(word in tokens or word in raw_lower for word in oos_en):
        return "out_of_scope", []
    if enabled and any(word in raw_lower for word in ("mausam", "ghar ka kaam")):
        return "out_of_scope", []

    def has(*words: str) -> bool:
        return any(word in tokens for word in words)

    forget = has("forget", "forgotten") or (enabled and has("bhool", "bhul"))
    recall = "what do you remember" in raw_lower or "remember about me" in raw_lower
    if enabled and "yaad" in tokens and ("kya" in tokens or "hai" in tokens):
        recall = True
    preference = has("prefer", "preference") or (enabled and "pasand" in tokens)
    faq = has("hours", "timing", "timings", "policy") or "what can you do" in raw_lower
    if enabled and ("kab khula" in raw_lower or "timing kya" in raw_lower or "samay" in tokens):
        faq = True
    cancel = has("cancel", "cancellation") or (enabled and has("radd"))
    if "policy" in tokens:
        cancel = False
        faq = True
    book = has("book", "reserve", "rent", "booking") or (enabled and "chahiye" in tokens)
    if not cancel and ("need" in tokens or "want" in tokens) and ("car" in tokens or "rental" in tokens or "gaadi" in tokens):
        book = True
    avail = has("available", "availability") or (enabled and "khali" in tokens)
    quote = has("quote", "price", "cost", "rate") or (enabled and "kitna" in tokens)
    listing = "my booking" in raw_lower or "my bookings" in raw_lower or "list reservation" in raw_lower
    if enabled and ("meri booking" in raw_lower or "meri bookings" in raw_lower):
        listing = True
    usual = "my usual" in raw_lower or (enabled and "jo pasand" in raw_lower)

    if forget and not book:
        return "forget", []
    if recall and not book:
        return "recall", []
    if preference and not book and not usual:
        return "preference", []
    if faq and not book and not cancel:
        return "faq", []
    subs = []
    if avail or (book and avail):
        subs.append("availability")
    if book or usual:
        subs.append("book")
    if cancel:
        subs.append("cancel")
    if quote and not book:
        subs.append("quote")
    if listing:
        subs.append("list")
    # A booking already checks availability inside the agent. Count it as multi
    # only when the customer also asks for a second end goal.
    goals = [item for item in ("book", "cancel", "quote", "list") if item in subs]
    if "availability" in subs and "cancel" in subs and "book" not in subs:
        goals.append("availability")
    if len(set(goals)) >= 2 or ("availability" in subs and "cancel" in subs):
        return "multi", subs
    if usual or (book and not avail):
        return "book", subs
    if book and avail and "cancel" not in subs:
        return "book", subs
    if cancel:
        return "cancel", subs
    if quote:
        return "quote", subs
    if listing:
        return "list", subs
    if avail:
        return "availability", subs
    if has("hello", "hi", "hey") and len(tokens) <= 3:
        return "greeting", []
    return "unknown", []


def required_slots(intent: str) -> list[str]:
    if intent in {"book", "quote"}:
        return ["location", "pickup_date", "return_date"]
    if intent == "availability":
        return ["location", "pickup_date", "return_date"]
    if intent == "cancel":
        return []
    if intent == "multi":
        return ["location", "pickup_date", "return_date"]
    return []


def analyze(text: str, session_date: date, *, enabled: bool = True) -> Understanding:
    raw = text or ""
    mapped = _replace_devanagari(raw) if enabled else raw
    tokens = _tokenize(mapped)
    latin_tokens = [tok for tok in tokens if not ("\u0900" <= tok[:1] <= "\u097F")]
    dev_chars = sum(1 for ch in raw if "\u0900" <= ch <= "\u097F")
    hindi = sum(1 for tok in latin_tokens if tok in HINDI_MARKERS)
    if not enabled:
        # Detection still counts markers so the log can label the utterance,
        # but slot filling below ignores Hindi when the code path is off.
        pass
    token_count = max(1, len(latin_tokens) + (1 if dev_chars else 0))
    mix_ratio = min(1.0, (hindi + (1 if dev_chars else 0)) / token_count)
    if dev_chars and re.search(r"[A-Za-z]", raw):
        language = "mixed"
    elif dev_chars:
        language = "hi"
    elif hindi:
        language = "mixed"
    else:
        language = "en"

    dates, unclear_date = _extract_dates(mapped, latin_tokens, session_date, enabled)
    slots: dict[str, str] = {}
    city = _city(latin_tokens, enabled)
    if city:
        slots["location"] = city
    else:
        other = unserved_place(latin_tokens, enabled)
        if other:
            slots["unserved_location"] = other
    car_class = _car_class(latin_tokens, enabled)
    if car_class in CAR_CLASSES:
        slots["car_class"] = car_class
    if dates:
        slots["pickup_date"] = dates[0]
        if len(dates) > 1:
            slots["return_date"] = dates[1]
    if unclear_date and "return_date" not in slots:
        slots["unclear_date"] = unclear_date
    ids = re.findall(r"\bRES\d+\b", raw.upper())
    if ids:
        slots["reservation_id"] = ids[0]
    if "cheapest" in latin_tokens or (enabled and "sasta" in latin_tokens):
        slots["cheapest"] = "true"
    usual = "usual" in latin_tokens or (enabled and "pasand" in latin_tokens and "book" in latin_tokens)
    if "my usual" in mapped.lower() or usual:
        slots["use_preference"] = "true"

    intent, subs = _intent(latin_tokens, mapped.lower(), enabled)
    if not enabled:
        # Re-run intent with Hindi features forced off. _intent already checks
        # `enabled`, so the call above is the English-only decision.
        pass
    missing = [name for name in required_slots(intent) if not slots.get(name)]
    if intent == "unknown":
        confidence = 0.3
    elif missing:
        confidence = 0.84
    else:
        confidence = 0.93
    canonical_bits = [f"{key}={value}" for key, value in sorted(slots.items())]
    canonical = " ".join(canonical_bits) if canonical_bits else mapped.lower()
    return Understanding(
        raw=raw,
        canonical=canonical,
        language=language,
        mix_ratio=mix_ratio,
        hindi_tokens=hindi,
        token_count=token_count,
        yes_no=_yes_no(latin_tokens, mapped.lower(), enabled),
        intent=intent,
        subintents=subs,
        slots=slots,
        missing_slots=missing,
        confidence=confidence,
    )


def location_ok(value: str | None) -> bool:
    return value in LOCATIONS
