"""Remove personal details before anything is written to the log."""

from __future__ import annotations

import re

_EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.\w+\b")
_PHONE = re.compile(r"\b(?:\+91[\s-]*)?[6-9]\d{9}\b")
_LICENSE = re.compile(r"\b[A-Z]{2}[- ]?\d{2}[- ]?[A-Z]{1,2}[- ]?\d{4,7}\b", re.I)
_AADHAR = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")


def redact(text: str, extra_names: list[str] | None = None) -> str:
    if not text:
        return ""
    cleaned = _EMAIL.sub("[redacted-email]", text)
    cleaned = _PHONE.sub("[redacted-phone]", cleaned)
    cleaned = _LICENSE.sub("[redacted-licence]", cleaned)
    cleaned = _AADHAR.sub("[redacted-id]", cleaned)
    for name in extra_names or []:
        name = name.strip()
        if len(name) < 3:
            continue
        cleaned = re.sub(re.escape(name), "[redacted-name]", cleaned, flags=re.I)
    return cleaned
