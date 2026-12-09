"""Command line. `turn` prints one JSON object on stdout and nothing else."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from servicemate.agent import Dialogue
from servicemate.config import Settings
from servicemate.db import open_database
from servicemate.logutil import JsonlLog


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="servicemate")
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="Interactive desk session")
    _add_common(chat)
    turn = sub.add_parser("turn", help="Handle one utterance and print JSON")
    _add_common(turn)
    turn.add_argument("--text", required=True)

    seed = sub.add_parser("seed", help="Create or reset the sqlite database")
    seed.add_argument("--db", default="")
    seed.add_argument("--reset", action="store_true")

    evaluate = sub.add_parser("eval", help="Run the fixed test plan and write a log")
    evaluate.add_argument("--db-dir", default="data/eval_work")
    evaluate.add_argument("--log", default="logs/eval.jsonl")
    evaluate.add_argument("--output", default="eval/output/summary.json")

    args = parser.parse_args(argv)
    if args.command == "seed":
        settings = Settings.from_env()
        path = Path(args.db) if args.db else settings.db_path
        open_database(path, reset=args.reset).close()
        print(f"seeded {path}")
        return 0
    if args.command == "eval":
        from servicemate.evalrunner import run_evaluation

        return run_evaluation(Path(args.db_dir), Path(args.log), Path(args.output))
    if args.command == "chat":
        return _chat(args)
    return _turn(args)


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--customer", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--date", required=True, help="Session date YYYY-MM-DD")
    parser.add_argument("--db", default="")
    parser.add_argument("--log", default="")
    parser.add_argument("--prompt-version", default="")
    parser.add_argument("--prompting", default="", choices=["", "zeroshot", "fewshot"])
    parser.add_argument("--orchestrator", default="", choices=["", "auto", "react", "baseline"])
    parser.add_argument("--language-code", default="", choices=["", "on", "off"])
    parser.add_argument("--short-term", default="", choices=["", "window", "summary"])
    parser.add_argument("--ranker", default="", choices=["", "similarity", "relevance", "recency"])
    parser.add_argument("--budget", default="", choices=["", "drop_history_first", "drop_memory_first"])
    parser.add_argument("--paraphrase", default="", choices=["", "on", "off"])
    parser.add_argument("--model", default="")


def _settings_from_args(args) -> Settings:
    settings = Settings.from_env()
    if args.db:
        settings.db_path = Path(args.db)
    if args.log:
        settings.log_path = Path(args.log)
    if args.prompt_version:
        settings.prompt_version = args.prompt_version
    if args.prompting:
        settings.prompting = args.prompting
    if args.orchestrator:
        settings.orchestrator = args.orchestrator
    if args.language_code:
        settings.language_code = args.language_code
    if args.short_term:
        settings.short_term = args.short_term
    if args.ranker:
        settings.memory_ranker = args.ranker
    if args.budget:
        settings.budget_strategy = args.budget
    if args.paraphrase:
        settings.paraphrase = args.paraphrase
    if args.model:
        settings.model = args.model
    return settings


def _turn(args) -> int:
    settings = _settings_from_args(args)
    db = open_database(settings.db_path)
    log = JsonlLog(settings.log_path, db.names())
    try:
        dialogue = Dialogue(
            db,
            settings,
            log,
            customer_id=args.customer,
            session_id=args.session,
            session_date=args.date,
        )
        result = dialogue.handle(args.text)
    finally:
        db.close()
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    return 0


def _chat(args) -> int:
    settings = _settings_from_args(args)
    db = open_database(settings.db_path)
    log = JsonlLog(settings.log_path, db.names())
    dialogue = Dialogue(
        db,
        settings,
        log,
        customer_id=args.customer,
        session_id=args.session,
        session_date=args.date,
    )
    print("ServiceMate car desk. Type 'quit' to leave.")
    try:
        while True:
            text = input("you> ").strip()
            if text.lower() in {"quit", "exit"}:
                break
            if not text:
                continue
            result = dialogue.handle(text)
            print("desk> " + result["reply"])
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
