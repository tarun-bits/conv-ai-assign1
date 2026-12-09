"""Runtime settings. Values are overridable from the environment or the CLI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPT_DIR = ROOT / "prompts"

# Group 129 row in the variant table.
GROUP_NUMBER = 129
VARIANT = "V22"
DOMAIN = "car_rental"
SPECIAL_CHALLENGE = "mixed_language"

# Context budget for the prompt sent to the model, not counting the reply reserve.
# Justified in README: v2 system prompt, canonicalizer hints, state and a short
# history fit with room left for a reply. This is our choice, not variant 1.
CONTEXT_BUDGET = 3200
REPLY_RESERVE = 500
SYSTEM_TOKEN_CAP = 900
STATE_TOKEN_CAP = 250
MEMORY_TOKEN_CAP = 400

SHORT_TERM_WINDOW = 4
SUMMARY_RECENT_TURNS = 2
MAX_REACT_STEPS = 6
MAX_IDENTICAL_FAILURES = 2

LOCATIONS = ("Bengaluru", "Delhi", "Mumbai", "Hyderabad")
CAR_CLASSES = ("economy", "compact", "sedan", "suv", "luxury")

AGENT_INTENTS = frozenset({"book", "cancel", "quote", "multi"})
MUTATING_TOOLS = frozenset({"make_reservation", "cancel_reservation"})

# Illustrative USD per 1M tokens. Used only to price tokens measured in the log.
# Replace with the invoice rates of the models you actually call.
PRICE_USD_PER_MILLION = {
    "Qwen/Qwen2.5-1.5B-Instruct": {"input": 0.0, "output": 0.0},
    "microsoft/Phi-3-mini-4k-instruct": {"input": 0.0, "output": 0.0},
}

# Assumed desk volume for the monthly estimate. A single city counter, not a chain.
ASSUMED_CONVERSATIONS_PER_DAY = 120
ASSUMED_DAYS_PER_MONTH = 30

# Temperature and top_p follow the prompting lab: greedy settings for JSON
# and tool decisions, a slightly more open setting only for a customer reply.
GENERATION = {
    "extract": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 280},
    "react": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 280},
    "respond": {"temperature": 0.3, "top_p": 0.9, "max_tokens": 180},
    "summarize": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 160},
    "repair": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 280},
}


@dataclass
class Settings:
    llm: str = "local"
    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    model_b: str = "microsoft/Phi-3-mini-4k-instruct"
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    db_path: Path = ROOT / "data" / "servicemate.db"
    log_path: Path = ROOT / "logs" / "servicemate.jsonl"
    prompt_version: str = "v2"
    prompting: str = "fewshot"
    orchestrator: str = "auto"
    language_code: str = "on"
    short_term: str = "summary"
    memory_ranker: str = "similarity"
    budget_strategy: str = "drop_history_first"
    paraphrase: str = "off"

    @classmethod
    def from_env(cls) -> "Settings":
        data = cls()
        data.llm = os.getenv("SERVICEMATE_LLM", data.llm)
        data.model = os.getenv("SERVICEMATE_MODEL", data.model)
        data.model_b = os.getenv("SERVICEMATE_MODEL_B", data.model_b)
        data.base_url = os.getenv("OPENAI_BASE_URL", data.base_url)
        data.api_key = os.getenv("OPENAI_API_KEY", data.api_key)
        if os.getenv("SERVICEMATE_DB"):
            data.db_path = Path(os.environ["SERVICEMATE_DB"])
        if os.getenv("SERVICEMATE_LOG"):
            data.log_path = Path(os.environ["SERVICEMATE_LOG"])
        data.prompt_version = os.getenv("SERVICEMATE_PROMPT_VERSION", data.prompt_version)
        data.prompting = os.getenv("SERVICEMATE_PROMPTING", data.prompting)
        data.orchestrator = os.getenv("SERVICEMATE_ORCHESTRATOR", data.orchestrator)
        data.language_code = os.getenv("SERVICEMATE_LANGUAGE_CODE", data.language_code)
        data.short_term = os.getenv("SERVICEMATE_SHORT_TERM", data.short_term)
        data.memory_ranker = os.getenv("SERVICEMATE_MEMORY_RANKER", data.memory_ranker)
        data.budget_strategy = os.getenv("SERVICEMATE_BUDGET_STRATEGY", data.budget_strategy)
        data.paraphrase = os.getenv("SERVICEMATE_PARAPHRASE", data.paraphrase)
        return data

    @property
    def language_enabled(self) -> bool:
        return self.language_code.strip().lower() in {"on", "1", "true", "yes"}
