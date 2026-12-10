"""Token counts in the tokenizer of the model that is actually called.

The context budget (memory.trim_context) and the per-message counts in the
log use the Hugging Face tokenizer of the active model (Qwen or Phi-3), the
same one llm.py uses for `prompt_tokens`. So a budget of 3,200 means 3,200
tokens of that model, and Phi-3's 4k window cannot be overrun by a prompt
that only looked small in another tokenizer.

This module calls existing tokenizers. It does not implement byte-pair
encoding. If the model's tokenizer cannot be loaded (for example the fake
model in tests), it falls back to tiktoken o200k_base, and then to a rough
word-and-punctuation count; `tokenizer_name()` says which one was used.
"""

from __future__ import annotations

import re

_ACTIVE_MODEL: str | None = None
_HF_CACHE: dict[str, object] = {}
_TIKTOKEN = None


def set_model(model_id: str | None) -> None:
    """Called by the dialogue with the model it is about to use."""
    global _ACTIVE_MODEL
    _ACTIVE_MODEL = model_id


def _hf_tokenizer(model_id: str):
    if model_id in _HF_CACHE:
        return _HF_CACHE[model_id]
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    except Exception:  # not installed, offline, or not a real model id
        tokenizer = None
    _HF_CACHE[model_id] = tokenizer
    return tokenizer


class _WordEncoder:
    """Last-resort encoder: one id per word or punctuation run."""

    name = "words"

    def encode(self, text: str) -> list[int]:
        return [hash(piece) % 200_000 for piece in re.findall(r"\w+|[^\w\s]", text or "")]


def encoder_for(model: str | None = None):
    """A stable encoder for hashing text into token ids (memory embeddings).

    Kept on o200k_base so memory vectors do not change with the chat model.
    """
    global _TIKTOKEN
    if _TIKTOKEN is None:
        try:
            import tiktoken

            _TIKTOKEN = tiktoken.get_encoding("o200k_base")
        except Exception:
            _TIKTOKEN = _WordEncoder()
    return _TIKTOKEN


def _active_tokenizer(model: str | None):
    model_id = model or _ACTIVE_MODEL
    if model_id and not model_id.startswith("fake"):
        return _hf_tokenizer(model_id)
    return None


def tokenizer_name(model: str | None = None) -> str:
    model_id = model or _ACTIVE_MODEL
    if _active_tokenizer(model) is not None:
        return str(model_id)
    encoder = encoder_for()
    return "o200k_base" if encoder.__class__.__name__ != "_WordEncoder" else "words"


def estimate_tokens(text: str, model: str | None = None) -> int:
    if not text:
        return 0
    tokenizer = _active_tokenizer(model)
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return len(encoder_for().encode(text))


def estimate_messages(messages: list[dict], model: str | None = None) -> int:
    return sum(estimate_tokens(message.get("content") or "", model) for message in messages)
