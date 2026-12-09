"""Token counts for the model that ServiceMate is priced against.

gpt-4o-mini and gpt-4.1-mini both use tiktoken's o200k_base encoding.
This module calls that library. It does not implement byte-pair encoding.
When a hosted call returns usage, the client keeps those provider counts.
The budget trimmer and the mock model use this same encoding so offline
numbers are still counts from the target model's tokenizer.
"""

from __future__ import annotations

import tiktoken

TOKENIZER_MODEL = "gpt-4o-mini"
TOKENIZER_NAME = "o200k_base"

_encoder = None


def encoder_for(model: str | None = None):
    global _encoder
    name = model or TOKENIZER_MODEL
    try:
        found = tiktoken.encoding_for_model(name)
    except KeyError:
        found = tiktoken.get_encoding(TOKENIZER_NAME)
    if name in {None, TOKENIZER_MODEL, "mock-react-v1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini"}:
        _encoder = found
    return found


def estimate_tokens(text: str, model: str | None = None) -> int:
    if not text:
        return 0
    return len(encoder_for(model).encode(text))


def estimate_messages(messages: list[dict], model: str | None = None) -> int:
    enc = encoder_for(model)
    return sum(len(enc.encode(message.get("content") or "")) for message in messages)
