# F002 — Postgres FTS searched the whole database, not the evaluated dataset

Found 2026-12-20 on the first v2 run. Found by a suspicious number, not constructed.

- **Symptom:** PostgreSQL FTS scored P@1 = 0.14 on structured v2 queries while BM25 scored 1.000.
- **Investigation:** top-ranked jobs for the AI profile were correct AI-titled v2 jobs, so ranking was fine;
  the *labels* were the problem. The FTS SQL had no source filter and also returned v1 (`syn-*`) jobs that
  v2 labels have never judged, which count as non-relevant.
- **Root cause:** BM25's pool was built per dataset, the SQL query was not. It was invisible earlier because only
  v1 existed in the DB.
- **Fix:** SQL joins `job_sources` and filters by dataset source; the runner now raises if any retrieved doc is
  *unjudged* (`unjudged docs` guard), so a pool/label mismatch can never silently deflate or inflate metrics.
- **Before/after (v2 structured, P@1 / P@5):** FTS 0.143 / 0.086 -> 1.000 / 0.943. v1 structured results were
  re-run and are unchanged.
- **Regression test:** the runtime guard itself (no unit test yet; a DB-backed test of `run_pg` pool scoping is a TODO).
- **Remaining limitation:** the guard exists only in the baseline script, not yet in a reusable evaluation module.
