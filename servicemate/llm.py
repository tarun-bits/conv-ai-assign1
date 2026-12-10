"""Local causal LM client, same pattern as the Qwen and Phi-3 class labs.

Weights are loaded with Hugging Face transformers. No API key. The process
keeps one copy of each model in memory and reuses it across turns.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model: str
    purpose: str
    temperature: float
    tokenizer: str = ""


_LOADED: dict[str, "LocalCausalLM"] = {}


class LocalCausalLM:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.model = None
        self.tokenizer = None
        self.device = "cpu"

    def load(self) -> None:
        if self.model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise LLMError(
                "Install torch and transformers in the python312-seml environment. "
                "See requirements.txt."
            ) from exc
        if not torch.cuda.is_available():
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if torch.cuda.is_available():
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                dtype=torch.float16,
                device_map="auto",
                trust_remote_code=False,
            )
            device = "cuda"
        else:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                dtype=torch.float32,
                trust_remote_code=False,
            )
            model.to("cpu")
            device = "cpu"
        model.eval()
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def complete(self, *, messages: list[dict], purpose: str, temperature: float, max_tokens: int, top_p: float = 1.0) -> LLMResult:
        self.load()
        import torch

        started = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[1])
        generate_kwargs = {
            "max_new_tokens": max(16, int(max_tokens)),
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            generate_kwargs["temperature"] = float(temperature)
            generate_kwargs["top_p"] = float(top_p)
        with torch.no_grad():
            output = self.model.generate(**inputs, **generate_kwargs)
        new_tokens = output[0][prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return LLMResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=int(new_tokens.shape[0]),
            latency_ms=(time.perf_counter() - started) * 1000,
            model=self.model_id,
            purpose=purpose,
            temperature=temperature,
            tokenizer=self.model_id,
        )


def get_local_model(model_id: str) -> LocalCausalLM:
    cached = _LOADED.get(model_id)
    if cached is None:
        cached = LocalCausalLM(model_id)
        _LOADED[model_id] = cached
    return cached


def build_llm(settings):
    kind = (settings.llm or "local").strip().lower()
    if kind == "fake":
        # Tests and dry runs only. See servicemate/fake_llm.py.
        from servicemate.fake_llm import FakeLLM

        return FakeLLM()
    if kind not in {"local", ""}:
        raise LLMError(
            f"SERVICEMATE_LLM={kind!r} is not used. Use 'local' (Hugging Face model) or 'fake' (tests only)."
        )
    return get_local_model(settings.model)
