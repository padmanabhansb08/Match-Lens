# PROGRESS

## Done (verified, 2026-12-19)
- backend/ venv (Python 3.12.10); FastAPI 0.168.3, SQLAlchemy 2.1.10, Alembic 1.20.1, asyncpg 0.32.0, pytest 9.2.0, ruff 0.17.8.
- `app/eligibility/engine.py`: deterministic rules, 3-state output, per-rule evidence/confidence/version.
- `app/retrieval/rrf.py`, `app/retrieval/bm25.py`, `app/evaluations/metrics.py`.
- 29 tests pass; ruff clean.

## Commands
```
cd backend
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check . --exclude .venv
.venv\Scripts\python -m uvicorn app.main:app --reload
```

## Database (verified 2026-12-20)
- `docker compose up -d db` (pgvector/pgvector:pg16); `cd backend; .venv\Scripts\alembic upgrade head`.
- Models: backend/app/models/tables.py; migration in backend/migrations/versions/.
- Docker Desktop had to be started manually first.

## Ingestion (verified 2026-12-20)
- `backend/app/ingestion/{normalize,importer}.py`, `backend/app/extraction/rules.py`; generator `scripts/generate_synthetic_jobs.py`; CLI `scripts/import_jobs.py`.
- Load dev data: `cd backend; .venv\Scripts\python ..\scripts\import_jobs.py ..\data\fixtures\synthetic_jobs.json --source synthetic-dev --synthetic` (dev DB `matchlens` now holds 121 synthetic jobs; 120 active, 2 linked duplicates).
- Tests use a separate DB `matchlens_test` (create + `MATCHLENS_SYNC_DATABASE_URL=...matchlens_test alembic upgrade head`). 55 tests pass.

## Profiles & labels (verified 2026-12-20)
- `data/fixtures/profiles.json` (10 fictional), jobs now carry hand-written `truth`; `scripts/build_eval_dataset.py` -> `evaluations/datasets/v1/` (labels.csv 1210 pairs, annotation_candidates.csv 200 blank, manifest.json). `scripts/load_labels.py` loads to DB. Rubric is documented in the build script header.
- Splits: dev 6 / val 2 / test 2 profiles. Test split must not be used for tuning.
- Engine vs derived labels (hard rules, no skills): 1201 of 1210 pairs agree; the 9 disagreements are all the open F001b gap; no INELIGIBLE disagreements (`scripts/check_engine_vs_labels.py`).
- 67 tests pass.

## Baseline eval (measured 2026-12-20)
- `python scripts/run_baseline_eval.py [--reps 20] [--no-db-record]` (from backend/, venv). Writes evaluations/reports/ + `experiments` rows. See BENCHMARKS.md for numbers and caveats.
- Headline: benchmark is too easy (structured queries saturate at 1.000); only the natural-query set and `syn-0901` separate methods. Next: harder/less templated data before claiming hybrid gains.

## v2 dataset (2026-12-20)
- `python scripts/generate_synthetic_jobs_v2.py`; `python scripts/build_eval_dataset.py v2`; import: `import_jobs.py ../data/fixtures/synthetic_jobs_v2.json --source synthetic-dev-v2 --synthetic`; eval: `run_baseline_eval.py --dataset v2`.
- Use v2 for comparing methods. Experiments 5-12 are current; 1-4 superseded (see BENCHMARKS.md). 78 tests pass.
- Bug found and fixed: F002 (FTS searched all datasets).

## Embeddings (2026-12-20)
- Installed sentence-transformers 6.3.0 + torch 2.16 (CPU); model all-MiniLM-L6-v2 downloaded to the HF cache (~90 MB).
- `python scripts/index_embeddings.py --source synthetic-dev --source synthetic-dev-v2`; eval: `run_baseline_eval.py --dataset v2 --methods all`.
- Code: app/embeddings/{service,indexer}.py, app/retrieval/search.py; migration 4871a22fcb40 adds job_embeddings.content_hash. 87 tests pass.
- Result summary in BENCHMARKS.md: hybrid > keyword on v2 natural; semantic best on v1 natural; mixed, small n.

## Ranking stage (2026-12-20)
- Code: app/ranking/{config,features,zero_match,pipeline}.py; eval: `python scripts/run_ranking_eval.py [--no-db-record]` (needs Docker db up + embeddings indexed). 117 tests pass.
- Profile fixture gained projects / preferred_locations / work_style fields.
- Result headline (BENCHMARKS.md): eligibility filter is the big win; feature-ranking gain is mostly the skill feature the labels also use (circular).
- Docker Desktop must be running (`docker compose up -d db`); the app quit once mid-session and the interrupted run recorded nothing (re-run cleanly).

## Explanations (2026-12-20)
- Code: app/explanations/{schemas,validator,template,service,adapters}.py; eval: `python scripts/run_explanation_eval.py`. 138 tests pass.
- Source document id = job:<external_id>@<content_hash8>, so an edited job invalidates old explanations (tested).
- No LLM provider adapter exists yet; the LLM path is tested with a clearly-labelled fake only.

## Preference memory (2026-12-20)
- Code: app/memory/{model,taxonomy,extractor,engine,store}.py; migration 8f675d661e00; scenarios via `python scripts/build_memory_scenarios.py`; eval `python scripts/run_memory_eval.py`. 172 tests pass.
- Pipeline: `recommend(..., memory=prefs)` excludes jobs violating hard preferences (after eligibility), unknown attribute -> verification, all-excluded -> PREFERENCES_TOO_RESTRICTIVE.
- Ops lesson: I once chained `alembic downgrade -1` after an unverified failed upgrade; it dropped job_embeddings.content_hash. Repaired by backfilling from jobs.content_hash and `alembic stamp`; all 282 embeddings intact.

## LLM adapters (2026-12-20)
- Code: app/llm/{errors,base,http,adapters,factory}.py, app/memory/llm_extractor.py; config via MATCHLENS_LLM_* (see .env.example); eval `python scripts/run_llm_eval.py` (exits 2 / NOT RUN without a provider). 234 tests pass.
- LLM-proposed require/exclude/remove/exception intents are never applied automatically: `StatementResult.pending_confirmation` + `MemoryStore.confirm_pending`.
- Docker Desktop needed restarting again after the session restarted.

## API + auth (2026-12-22)
- Code: backend/app/api/{deps,errors,schemas}.py, api/routes/*, core/{db,security,ratelimit}.py, main.py; migration 10a99a5febe9 (user_sessions + profile preference columns). Docs: docs/api/README.md. 294 tests pass.
- Run: `cd backend; .venv\Scripts\python -m uvicorn app.main:app --reload` then http://127.0.0.1:8000/api/docs (Docker db must be up; embeddings must be indexed: scripts/index_embeddings.py).
- Make an admin: `python scripts/make_admin.py you@example.com`.
- Live smoke (dev DB, real MiniLM): register -> profile -> generate (5 recommended, 5 verification, 9 excluded) -> explanation -> delete account; first request ~30 s because the model loads.

## Feedback (2026-12-22)
- Code: app/feedback/policy.py (pure rules), api/routes/feedback.py, migration ce4601f09fba; generate() now hides dismissed jobs and marks `saved`. Tests moved shared setup to tests/apiharness.py + conftest.py (fixtures are opt-in via `usefixtures`, NOT autouse, so they cannot disturb other tests). 319 tests pass.
- Positive signals (save/interested) are recorded but do not influence ranking: no learning claim is made.

## Not done / known issues
- 0 human-reviewed labels. Spec aims for 200; the blank sheet needs a person to fill it.
- Open policy question F001b: jobs with no eligibility info at all (syn-0903) -> engine says ELIGIBLE; labels say verify.
- Extraction is rule-based and only sanity-checked by counts on synthetic text (templates I wrote myself); real-world accuracy is unmeasured and likely lower.
- Importer is synchronous (psycopg2); not yet exposed via API or background task.
- Not yet in schema: HNSW index (deferred until benchmarked), tables for usage events/annotation workflow, sessions/auth tokens. Embedding dim fixed at 384.
- Schema is untested under load; ingestion code does not exist yet, so tables are empty.
- No frontend, auth, ingestion, embeddings, LLM, dataset, dashboards, CI. No benchmark numbers exist; none are claimed.
- Eligibility has 20 scenarios, spec requires 30.

## Next
1. Start Docker (or confirm), bring up pgvector/pgvector Postgres, Alembic initial schema.
2. Job ingestion + 100 labelled synthetic jobs (labelled synthetic).
3. Evaluate BM25 baseline on that set, then embeddings + hybrid.
