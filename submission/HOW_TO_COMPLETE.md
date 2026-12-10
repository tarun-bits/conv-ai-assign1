# How to produce the final log and fill the report

Every number in `submission/report.md` must come from one unedited log, `logs/final.jsonl`, made by the commands below on the final code (`main` after all four fix branches are merged). Run them on Prayogshala (GPU) from the repo folder. On GPU the whole list takes about an hour; Phi-3 is the slowest.

## 0. Before you start

```bash
git checkout main && git pull
python -m pip install -r requirements.txt
python -m pytest -q tests          # must say all passed (uses the fake model, seconds)
rm -f logs/final.jsonl eval/output/summary.json
```

`--llm local` is the default, so these runs use the real model. Never use `--llm fake` for report numbers: it is a rule-based stand-in for tests.

## 1. Full test plan (54 cases), one run per setting

Each command appends to the same log under its own `--run-id`.

| Run id | Command (prefix: `python -m servicemate eval --log logs/final.jsonl`) | Report section |
| --- | --- | --- |
| `main` | `--run-id main` | Everything: 1(d), 3(a), 3(d), 4(a), 6, 7 |
| `phi3` | `--run-id phi3 --model microsoft/Phi-3-mini-4k-instruct` | 5(a) |
| `prompt-v1` | `--run-id prompt-v1 --prompt-version v1` | 2(a) |
| `zeroshot` | `--run-id zeroshot --prompting zeroshot` | 2(b) |
| `baseline` | `--run-id baseline --orchestrator baseline` | 3(c) |
| `react-all` | `--run-id react-all --orchestrator react` | 5(b) "before" (no workflow skip) |
| `lang-off` | `--run-id lang-off --language-code off` | 6 (V22 ablation) |
| `window` | `--run-id window --short-term window` | 4(b) |
| `recency` | `--run-id recency --ranker recency` | 4(c) |
| `budget-hist` | `--run-id budget-hist --context-budget 1500 --cases RET1,BOOK-EN,MULTI-EN,MULTI-EN-3` | 4(e) |
| `budget-mem` | `--run-id budget-mem --context-budget 1500 --budget drop_memory_first --cases RET1,BOOK-EN,MULTI-EN,MULTI-EN-3` | 4(e) |

For the two budget runs: look at the "Prompt budget" table for `main` first. Pick a `--context-budget` (reply reserve 500 included) small enough that history or memory has to be cut, but larger than system + state + turn lines, then use the same value for both runs. Say in the report why you chose it.

## 2. Extraction JSON against the answer key (53 messages)

Prefix: `python -m servicemate extract-eval --log logs/final.jsonl`

| Run id | Extra flags | Report section |
| --- | --- | --- |
| `x-v2-fewshot` | (none) | 2(a), 2(b) |
| `x-v2-zeroshot` | `--prompting zeroshot` | 2(b) |
| `x-v1-fewshot` | `--prompt-version v1` | 2(a) |
| `x-hints-off` | `--language-code off` | 6 (does the code hint help the model?) |
| `x-phi3` | `--model microsoft/Phi-3-mini-4k-instruct` | 5(a) |
| `x-t0-r3` | `--repeats 3` | 2(d) (greedy: should never change) |
| `x-t07-r3` | `--temperature 0.7 --repeats 3` | 2(d) |

## 3. Tables

```bash
python -m servicemate.report_tables --log logs/final.jsonl --lifecycle BOOK-EN > submission/tables.md
```

Price for 5(c): add `--price-in X --price-out Y` with a hosted rate you name and cite (the local models cost no API fee; the rate only makes token savings visible).

| Table in `tables.md` | Fills |
| --- | --- |
| Runs | 5(a) quality, speed, tokens; overview of every setting |
| Case success by category | 2(a), 2(b) end-to-end, 3(d), 7 |
| English vs mixed / Paired | 6 (accuracy and token cost, message tokens in the model's tokenizer) |
| Multi-step: ReAct vs baseline | 3(c) |
| Checks and recovery | 2(c) |
| Requests that need no agent | 5(b) (`main` vs `react-all`) |
| Monthly cost | 5(c) (`main` = after, `react-all` = before) |
| Prompt budget and short-term memory | 4(b) (`main` vs `window`), 4(e) (`budget-hist` vs `budget-mem`) |
| Extraction JSON vs answer key | 2(a), 2(b) incl. missing-detail and multi-ask, 2(d), 5(a) |
| Lifecycle of BOOK-EN | 1(d) |
| Failed cases | 7(b) |

Each table title names the log lines it reads, so a marker can recount any cell.

## 4. Commit the evidence

```bash
git add -f logs/final.jsonl eval/output/summary.json submission/tables.md
git commit -m "Final evaluation log and tables"
git tag assignment-1 && git push && git push --tags
```

Do not edit `logs/final.jsonl` by hand, and do not rerun into it after the report is filled. If you must rerun, start a new log and refill every table from it.

## 5. Report notes

- Remove the paraphrase mode from the report: it was removed from the code (it called the model and discarded the result).
- The token budget now counts in the running model's tokenizer; remove that item from Known limitations.
- The model now gets `CANONICAL_HINTS` from the language module (V22). `x-hints-off` vs `x-v2-fewshot` shows the effect.
- Test plan: 54 cases, 21 mixed (39%), 21 English/Hinglish pairs; update Appendix B.
- Contribution matrix: link each member's own PR for the branch they own.
- Disclose AI assistance (these fixes were drafted with Claude; each owner reviewed, ran and pushed their branch).
