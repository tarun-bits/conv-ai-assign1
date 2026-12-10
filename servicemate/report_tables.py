"""Print the report tables from an eval log. Every number comes from the log.

    python -m servicemate.report_tables --log logs/final.jsonl
    python -m servicemate.report_tables --log logs/final.jsonl --lifecycle BOOK-EN --run main

Runs are told apart by run_id (`python -m servicemate eval --run-id ...`).
Each table says which log lines it reads, so a marker can recount it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from servicemate.config import ASSUMED_CONVERSATIONS_PER_DAY, ASSUMED_DAYS_PER_MONTH

MULTI_STEP = {"multi_step", "multi_ask", "restart"}


def load(path: Path) -> list[dict]:
    events = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def by_run(events: list[dict]) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = defaultdict(list)
    for event in events:
        if event.get("run_id"):
            runs[event["run_id"]].append(event)
    return dict(runs)


def _rate(passed: int, total: int) -> str:
    if not total:
        return "n/a"
    return f"{passed}/{total} ({100 * passed / total:.0f}%)"


def _mean(values: list[float]) -> str:
    return f"{statistics.mean(values):.1f}" if values else "n/a"


def _median(values: list[float]) -> str:
    return f"{statistics.median(values):.0f}" if values else "n/a"


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def _of(events: list[dict], name: str) -> list[dict]:
    return [event for event in events if event.get("event") == name]


def _settings(events: list[dict]) -> dict:
    for event in events:
        if event.get("event") == "run_start":
            return event.get("settings") or {}
    return {}


# ---------------------------------------------------------------- tables


def overview(runs: dict) -> str:
    rows = []
    for run_id, events in runs.items():
        s = _settings(events)
        cases = _of(events, "case_result")
        llm = _of(events, "llm")
        checks = _of(events, "turn_check")
        rows.append(
            [
                run_id,
                "fake (rule-based, not a model)" if s.get("llm") == "fake" else str(s.get("model", "")).split("/")[-1],
                s.get("prompt_version", ""),
                s.get("prompting", ""),
                s.get("orchestrator", ""),
                s.get("language_code", ""),
                s.get("short_term", ""),
                s.get("memory_ranker", ""),
                s.get("budget_strategy", ""),
                _rate(sum(1 for c in cases if c["passed"]), len(cases)),
                sum(1 for c in checks if c.get("unsafe_claim")),
                len(llm),
                _mean([e["prompt_tokens"] for e in llm]),
                _mean([e["completion_tokens"] for e in llm]),
                _median([e["latency_ms"] for e in llm]),
            ]
        )
    return "### Runs (lines: run_start, case_result, turn_check, llm)\n\n" + _table(
        [
            "run", "model", "prompt", "prompting", "orchestrator", "language code", "short-term",
            "ranker", "budget", "cases passed", "unsafe claims", "model calls",
            "mean prompt tok/call", "mean completion tok/call", "median latency ms",
        ],
        rows,
    )


def by_category(runs: dict) -> str:
    categories = sorted({c["category"] for events in runs.values() for c in _of(events, "case_result")})
    rows = []
    for run_id, events in runs.items():
        cases = _of(events, "case_result")
        row = [run_id]
        for category in categories:
            subset = [c for c in cases if c["category"] == category]
            row.append(_rate(sum(1 for c in subset if c["passed"]), len(subset)))
        rows.append(row)
    return "### Case success by category (lines: case_result)\n\n" + _table(["run", *categories], rows)


def by_language(runs: dict) -> str:
    rows = []
    for run_id, events in runs.items():
        cases = _of(events, "case_result")
        checks = _of(events, "turn_check")
        row = [run_id]
        for language in ("en", "mixed"):
            subset = [c for c in cases if c.get("case_language") == language]
            turns = [t for t in checks if t.get("case_language") == language]
            row.append(_rate(sum(1 for c in subset if c["passed"]), len(subset)))
            row.append(_mean([(t.get("prompt_tokens") or 0) + (t.get("completion_tokens") or 0) for t in turns]))
            user = [t["user_tokens"] for t in turns if t.get("user_tokens") is not None]
            row.append(_mean(user))
        rows.append(row)
    return "### English vs mixed language (lines: case_result, turn_check)\n\n" + _table(
        [
            "run",
            "English success", "English model tok/turn", "English message tok",
            "Mixed success", "Mixed model tok/turn", "Mixed message tok",
        ],
        rows,
    ) + "\n\nModel tok/turn is prompt + completion tokens of the model calls in that turn (0 when the turn needed no model). Message tok is the customer's own message in the model's tokenizer."


def paired_language(runs: dict) -> str:
    """Same request in English and in Hinglish/Hindi (the "pair" field)."""
    rows = []
    for run_id, events in runs.items():
        cases = {c["case_id"]: c for c in _of(events, "case_result")}
        seen = set()
        both = en_only = mixed_only = neither = 0
        en_tok: list[float] = []
        mix_tok: list[float] = []
        for case_id, case in cases.items():
            other = case.get("pair")
            if not other or other not in cases or case.get("case_language") != "en" or case_id in seen:
                continue
            twin = cases[other]
            seen.update({case_id, other})
            if case["passed"] and twin["passed"]:
                both += 1
            elif case["passed"]:
                en_only += 1
            elif twin["passed"]:
                mixed_only += 1
            else:
                neither += 1
            en_tok.append((case.get("prompt_tokens") or 0) + (case.get("completion_tokens") or 0))
            mix_tok.append((twin.get("prompt_tokens") or 0) + (twin.get("completion_tokens") or 0))
        rows.append([run_id, both + en_only + mixed_only + neither, both, en_only, mixed_only, neither, _mean(en_tok), _mean(mix_tok)])
    return "### Paired English vs mixed-language cases (lines: case_result with pair)\n\n" + _table(
        ["run", "pairs", "both pass", "only English passes", "only mixed passes", "both fail", "English model tok/case", "Mixed model tok/case"], rows
    )


def multi_step(runs: dict) -> str:
    rows = []
    for run_id, events in runs.items():
        cases = [c for c in _of(events, "case_result") if c["category"] in MULTI_STEP]
        checks = [t for t in _of(events, "turn_check") if t.get("category") in MULTI_STEP]
        book_tools = [len(t.get("tools") or []) for t in checks if t.get("case_id") == "BOOK-EN"]
        rows.append(
            [
                run_id,
                _rate(sum(1 for c in cases if c["passed"]), len(cases)),
                sum(1 for t in checks if t.get("unsafe_claim")),
                sum(book_tools) if book_tools else "n/a",
                _mean([t.get("prompt_tokens") or 0 for t in checks]),
                _mean([t.get("llm_calls") or 0 for t in checks]),
            ]
        )
    return "### Multi-step cases: ReAct vs baseline (lines: case_result, turn_check; categories multi_step, multi_ask, restart)\n\n" + _table(
        ["run", "success", "unsafe claims", "tool calls in BOOK-EN", "mean prompt tok/turn", "mean model calls/turn"], rows
    )


def recovery(runs: dict) -> str:
    rows = []
    for run_id, events in runs.items():
        llm = _of(events, "llm")
        checks = _of(events, "turn_check")
        recovered = [t for t in checks if t.get("recovered")]
        rows.append(
            [
                run_id,
                sum(1 for e in llm if e.get("purpose") == "extract"),
                sum(1 for e in llm if e.get("purpose") == "repair"),
                len(recovered),
                sum(1 for t in recovered if t.get("passed")),
            ]
        )
    return "### Checks and recovery (lines: llm purpose=extract/repair, turn_check recovered)\n\n" + _table(
        ["run", "extract calls", "repair calls (failed format check)", "turns with recovered=true", "of those, turn passed"], rows
    )


def workflow(runs: dict) -> str:
    rows = []
    for run_id, events in runs.items():
        checks = [t for t in _of(events, "turn_check") if t.get("category") == "workflow_not_agent"]
        cases = [c for c in _of(events, "case_result") if c["category"] == "workflow_not_agent"]
        llm = [e for e in _of(events, "llm") if e.get("category") == "workflow_not_agent"]
        rows.append(
            [
                run_id,
                _mean([(t.get("prompt_tokens") or 0) + (t.get("completion_tokens") or 0) for t in checks]),
                _mean([t.get("llm_calls") or 0 for t in checks]),
                _median([t.get("wall_ms") or 0 for t in checks]),
                f"{sum(e['latency_ms'] for e in llm):.0f}",
                _rate(sum(1 for c in cases if c["passed"]), len(cases)),
            ]
        )
    return "### Requests that need no agent (lines: turn_check, llm, case_result; category workflow_not_agent)\n\n" + _table(
        ["run", "mean tokens/turn", "mean model calls/turn", "median turn time ms", "total model ms", "success"], rows
    )


def cost(runs: dict, price_in: float, price_out: float, per_day: int, days: int) -> str:
    rows = []
    monthly = per_day * days
    for run_id, events in runs.items():
        cases = _of(events, "case_result")
        llm = _of(events, "llm")
        if not cases:
            continue
        mean_in = statistics.mean(c.get("prompt_tokens") or 0 for c in cases)
        mean_out = statistics.mean(c.get("completion_tokens") or 0 for c in cases)
        ms_per_case = sum(e["latency_ms"] for e in llm) / len(cases)
        usd = monthly * (mean_in * price_in + mean_out * price_out) / 1e6
        rows.append(
            [run_id, f"{mean_in:.0f}", f"{mean_out:.0f}", f"{usd:.2f}", f"{ms_per_case * monthly / 3.6e6:.1f}"]
        )
    note = (
        f"Assumes {per_day} conversations/day x {days} days = {monthly}/month; one conversation = one test case. "
        f"Price: {price_in} USD per 1M input tokens, {price_out} USD per 1M output tokens."
    )
    return "### Monthly cost (lines: case_result tokens, llm latency_ms)\n\n" + _table(
        ["run", "mean input tok/conversation", "mean output tok/conversation", "USD/month", "model hours/month"], rows
    ) + "\n\n" + note


def lifecycle(events: list[dict], case_id: str) -> str:
    rows = []
    for event in events:
        if event.get("case_id") != case_id:
            continue
        kind = event.get("event")
        if kind == "llm":
            phase = {"extract": "understand", "repair": "understand (repair)", "react": "plan / think", "respond": "respond"}.get(
                event.get("purpose"), event.get("purpose")
            )
            rows.append([event.get("turn_no"), phase, event.get("purpose"), "", event["prompt_tokens"], event["completion_tokens"], f"{event['latency_ms']:.0f}"])
        elif kind == "tool":
            rows.append([event.get("turn_no"), "act -> observe", event.get("tool"), "ok" if event.get("ok") else event.get("error_code"), 0, 0, f"{event.get('latency_ms', 0):.1f}"])
        elif kind == "turn_check":
            rows.append([event.get("turn_no"), "respond", "reply sent", "pending" if event.get("pending") else "", "", "", f"{event.get('wall_ms', 0):.0f} (turn)"])
    return f"### Lifecycle of {case_id} (lines: llm, tool, turn_check with case_id={case_id})\n\n" + _table(
        ["turn", "phase", "call", "result", "prompt tok", "completion tok", "ms"], rows
    )


def failures(runs: dict) -> str:
    lines = ["### Failed cases (lines: case_result passed=false)", ""]
    for run_id, events in runs.items():
        bad = [c for c in _of(events, "case_result") if not c["passed"]]
        lines.append(f"- **{run_id}**: " + (", ".join(c["case_id"] for c in bad) if bad else "none"))
    return "\n".join(lines)


def prompt_budget(runs: dict) -> str:
    """Task 4(b) and 4(e): prompt shares, cuts, and what history no longer shows."""
    rows = []
    for run_id, events in runs.items():
        parts = [e["prompt_parts"] for e in _of(events, "llm") if e.get("prompt_parts")]
        if not parts:
            rows.append([run_id] + ["n/a"] * 10)
            continue
        budget = parts[0].get("budget") or 0
        missing: dict[str, int] = defaultdict(int)
        for item in parts:
            for key in item.get("history_missing") or []:
                missing[key] += 1
        total = [sum(item.get(k, 0) for k in ("system", "state", "memory", "history", "hint")) for item in parts]
        rows.append(
            [
                run_id,
                f"{parts[0].get('short_term')} / {parts[0].get('budget_strategy')} / {budget}",
                _mean([item.get("system", 0) for item in parts]),
                _mean([item.get("state", 0) for item in parts]),
                _mean([item.get("memory", 0) for item in parts]),
                _mean([item.get("history", 0) for item in parts]),
                _mean([item.get("hint", 0) for item in parts]),
                f"{max(total)} ({100 * max(total) / budget:.0f}%)" if budget else max(total),
                f"{sum(1 for i in parts if i.get('history_lines_cut'))} / {sum(i.get('history_lines_cut', 0) for i in parts)}",
                f"{sum(1 for i in parts if i.get('memory_lines_cut'))} / {sum(i.get('memory_lines_cut', 0) for i in parts)}",
                ", ".join(f"{key} x{count}" for key, count in sorted(missing.items())) or "none",
            ]
        )
    return "### Prompt budget and short-term memory (lines: llm prompt_parts)\n\n" + _table(
        [
            "run", "short-term / budget strategy / usable budget", "system tok", "state tok", "memory tok",
            "history tok", "turn lines tok", "largest prompt (share of budget)",
            "calls with history cut / lines cut", "calls with memory cut / lines cut",
            "known details not in history text (calls)",
        ],
        rows,
    ) + "\n\nToken counts are in the tokenizer named in prompt_parts.tokenizer (the model that ran)."


def extraction(runs: dict) -> str:
    """Task 2(a), 2(b), 2(d): raw model JSON scored against eval/extract_gold.py."""
    rows = []
    for run_id, events in runs.items():
        lines = _of(events, "extract_eval")
        if not lines:
            continue
        first = [e for e in lines if e.get("repeat", 0) == 0]
        n = len(first)

        def pct(items: list[dict], key: str) -> str:
            scored = [e for e in items if e.get(key) is not None]
            return _rate(sum(1 for e in scored if e[key]), len(scored)) if scored else "n/a"

        both = lambda e: e.get("intent_ok") and e.get("slots_ok")  # noqa: E731
        groups = {}
        for item in first:
            groups.setdefault((item["case_id"], item.get("turn")), set())
        for item in lines:
            groups.setdefault((item["case_id"], item.get("turn")), set()).add(
                (item.get("intent"), tuple(item.get("slot_errors") or []))
            )
        unstable = sum(1 for outputs in groups.values() if len(outputs) > 1)
        e0 = first[0]
        rows.append(
            [
                run_id,
                str(e0.get("model", "")).split("/")[-1],
                f"{e0.get('prompt_version')}/{e0.get('prompting')}/hints {e0.get('language_code')}",
                f"{e0.get('temperature')}",
                n,
                pct(first, "json_valid"),
                pct(first, "format_ok"),
                pct(first, "intent_ok"),
                pct(first, "slots_ok"),
                _rate(sum(1 for e in first if both(e)), n),
                _rate(sum(1 for e in first if e.get("hard") == "missing" and both(e) and e.get("missing_ok")), sum(1 for e in first if e.get("hard") == "missing")),
                _rate(sum(1 for e in first if e.get("hard") == "multi" and both(e)), sum(1 for e in first if e.get("hard") == "multi")),
                _rate(sum(1 for e in first if e.get("language") == "en" and both(e)), sum(1 for e in first if e.get("language") == "en")),
                _rate(sum(1 for e in first if e.get("language") != "en" and both(e)), sum(1 for e in first if e.get("language") != "en")),
                _mean([e["prompt_tokens"] for e in first]),
                _median([e["latency_ms"] for e in first]),
                f"{unstable}/{len(groups)}" if any(e.get("repeat", 0) > 0 for e in lines) else "-",
            ]
        )
    if not rows:
        return "### Extraction JSON vs answer key (lines: extract_eval)\n\nNo extract-eval runs in this log."
    return "### Extraction JSON vs answer key (lines: extract_eval, first repeat unless noted)\n\n" + _table(
        [
            "run", "model", "prompt / method / hints", "temp", "messages", "JSON valid", "format checks pass",
            "intent right", "slots right", "intent and slots right", "missing-detail (also missing_slots right)",
            "multi-ask", "English", "mixed", "mean prompt tok", "median ms", "outputs changed across repeats",
        ],
        rows,
    )


EXTRA_TABLES: list = [("prompt_budget", prompt_budget), ("extraction", extraction)]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="report_tables")
    parser.add_argument("--log", required=True)
    parser.add_argument("--run", action="append", default=[], help="Only these run ids (repeatable)")
    parser.add_argument("--lifecycle", default="", help="Case id for the Task 1(d) lifecycle table")
    parser.add_argument("--price-in", type=float, default=0.15, help="USD per 1M input tokens (state the source in the report)")
    parser.add_argument("--price-out", type=float, default=0.60, help="USD per 1M output tokens")
    parser.add_argument("--per-day", type=int, default=ASSUMED_CONVERSATIONS_PER_DAY)
    parser.add_argument("--days", type=int, default=ASSUMED_DAYS_PER_MONTH)
    args = parser.parse_args(argv)

    runs = by_run(load(Path(args.log)))
    if args.run:
        runs = {key: value for key, value in runs.items() if key in set(args.run)}
    if not runs:
        print("No runs found in the log.")
        return 1
    eval_runs = {key: value for key, value in runs.items() if _of(value, "case_result")}
    all_runs, runs = runs, eval_runs
    parts = [
        overview(runs),
        by_category(runs),
        by_language(runs),
        paired_language(runs),
        multi_step(runs),
        recovery(runs),
        workflow(runs),
        cost(runs, args.price_in, args.price_out, args.per_day, args.days),
        failures(runs),
    ]
    parts.extend(function(all_runs if name == "extraction" else runs) for name, function in EXTRA_TABLES)
    if args.lifecycle and runs:
        first = next(iter(runs.values()))
        parts.append(lifecycle(first, args.lifecycle))
    print("\n\n".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
