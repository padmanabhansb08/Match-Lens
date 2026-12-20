# F004 - rule-based preference parser silently half-understood three paraphrases

Found 2026-12-20 by the paraphrase-robustness evaluation (`scripts/run_memory_eval.py`), which uses 24
statements deliberately written outside the parser's patterns. The statements are constructed test cases.

| statement | before | why it is wrong |
|---|---|---|
| "Only interested in remote or hybrid." | stored a HARD `require work_mode=remote` | dropped "or hybrid": a wrong dealbreaker |
| "I want AI roles, preferably in Bengaluru." | stored `prefer ai`, silently ignored Bengaluru | applied half the sentence |
| "I prefer remote but hybrid is OK." (with `require remote`) | added a redundant `prefer remote`, ignored "hybrid is OK" | misleading history |

- **Root cause:** each regex matched a fragment and ignored the rest of the clause.
- **Fix:** (1) lists/disjunctions of modes or families ("remote or hybrid", "AI and data") are refused;
  (2) a clause that names another city/family/mode outside the matched span is refused (`_finish` guard);
  (3) `prefer X` when `require X` already exists is a no-op. Refused clauses are reported as unparsed and change nothing.
- **Regression tests:** `test_half_understood_statements_change_nothing`, `test_preferring_what_is_already_required_is_a_noop`.
- **Before / after (24 paraphrases):** wrong parses 3 -> 0; correct 4 -> 6 (two became correct-by-doing-nothing);
  18 left safely unparsed. Only **4 of 24** were truly understood, so the grammar is narrow. These guards were
  derived from this very set, so it is no longer a held-out test for them.
- **Remaining limitation:** coverage of natural phrasing is low. An LLM extractor proposing the same typed intents
  (through the same reducer) is the intended way to widen it; none is wired up yet.
