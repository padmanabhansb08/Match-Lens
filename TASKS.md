# TASKS
Statuses: NOT STARTED | IN PROGRESS | IMPLEMENTED | VERIFIED | BLOCKED

| Task | Status | Verification |
|---|---|---|
| Workspace + Python venv + pinned deps | VERIFIED | `pip freeze` versions in backend/pyproject.toml |
| FastAPI skeleton, config, request-ID, /health, /version | VERIFIED | tests/test_api.py |
| Deterministic eligibility engine (7 rules) | VERIFIED | 20 unit tests in tests/test_eligibility.py (spec asks for 30 scenarios: NOT yet met) |
| Reciprocal Rank Fusion | VERIFIED | worked-example test |
| In-memory BM25 reference baseline | VERIFIED | tests/test_retrieval_metrics.py |
| Ranking metrics (P@k, R@k, MRR, NDCG, hit rate) | VERIFIED | hand-computed expectations |
| PostgreSQL + pgvector + Alembic schema | VERIFIED | 27 tables; upgrade/downgrade/upgrade ran clean; 6 integration tests (FTS weighting, pgvector cosine, dim check, unique/CHECK constraints) |
| Preference memory: versioned reducer, rule-based parser, conflicts, exceptions, forget+cascade, temporary, undo, confirmed purge, advisory-lock concurrency, pipeline hook | VERIFIED (deterministic path) | 54 scenarios, 23 pure + 8 Postgres + 2 pipeline tests incl. concurrency, experiment 43. NOT done: LLM extractor, auth/profiles/resume upload, conversation API, memory UI, profile-fact extraction (graduation year etc.), hard/soft 'priority' weights |
| Job ingestion: CSV/JSON import, normalisation, rule extraction w/ evidence, idempotency, dedup, versioning, expiry | VERIFIED | 20 new tests (units + Postgres); live DB import then re-import = 0 changes. NOT done: manual-paste/URL fetch/ATS feeds, admin stats UI, API endpoints, cache invalidation |
| 10 fictional profiles + derived labels (1210 pairs, dev/val/test by profile) | VERIFIED | 10 dataset tests; labels.csv + manifest.json in evaluations/datasets/v1; loaded to evaluation_labels. ALL labels are `derived`; 0 human-reviewed (200-pair blank annotation sheet exported) |
| 100+ job synthetic dev set | IMPLEMENTED | 121 jobs in data/fixtures/synthetic_jobs.json (110 templated + 11 deliberate edge cases). Jobs only: no candidate profiles or relevance labels yet, so nothing is evaluable |
| Baseline eval harness (runner, metrics aggregation, reports, experiments rows) | VERIFIED | 5 runner tests; 4 experiments recorded; 2-run determinism check; BENCHMARKS.md |
| Harder v2 dataset (161 jobs, paraphrase/generic/misleading/hybrid/non-tech) + labels + 3 query variants | VERIFIED | 6 v2 dataset tests; experiments 9-12; still derived labels, same author as the text |
| Embeddings (MiniLM, pgvector), idempotent indexer w/ staleness, semantic + RRF hybrid, query cache | VERIFIED | 9 new tests (+ real-model smoke); experiments 13-36. NOT done: HNSW index, section-level embeddings, cross-encoder rerank, query expansion, 1k/10k scale benchmark, re-embed CLI for model swaps |
| Ranking pipeline: adaptive retrieval -> eligibility -> verification queue -> 6 weighted features -> threshold -> company diversity; zero-match classifier (8 categories) | VERIFIED | 21 pure + 9 DB pipeline tests; experiments 37-41. NOT done: transferable-skill matching, previously-dismissed persistence, counterfactuals, cross-encoder rerank, hard-preference handling, UI/API endpoints |
| LLM provider adapters (OpenAI-compatible, Gemini, Ollama) + resilience + LLM preference extractor with confirmation | IMPLEMENTED; VERIFIED ONLY AGAINST MOCKS | 61 tests; no live call has ever been made, no LLM quality measured. NOT done: tool-calling agent loop, streaming, provider-side structured-output schemas, embeddings via provider, async client |
| Evidence-grounded explanations: typed claims, independent validator, deterministic template, validated LLM path with fallback | VERIFIED (template path); LLM path VERIFIED ONLY WITH A FAKE PROVIDER | 21 tests + experiment 42. NOT done: real provider adapters (Gemini/OpenAI/Ollama), entailment check of claim text (F003), user correction/report UI, persistence/API, 'compare two jobs', regeneration on change (staleness is detected by doc_id, not triggered) |
| LLM adapters + agent tools | NOT STARTED | |
| Evaluation lab + dashboard | NOT STARTED | |
| Feedback system | NOT STARTED | |
| FastAPI + auth: 33 operations, sessions, argon2id, CSRF header, rate limits, structured errors, per-user isolation, degraded modes, export/delete account | VERIFIED | 60 HTTP tests on the test DB + one live smoke run against the dev DB with the real embedder. NOT done: feedback, conversations, resume upload, URL ingestion, evaluation run/annotation endpoints, email verification, password reset, distributed rate limiting |
| Feedback: 14 actions, scoped hide/restore/temporary, drift-guarded preference suggestions (never auto-applied), admin triage + analytics, consented anonymised regression-case export | VERIFIED | 12 policy tests + 13 HTTP tests; invariant 'dismissed jobs never resurface' checked in admin summary. NOT done: using positive signals (save/interested) in ranking, feedback UI, automatic conversion of cases into the evaluation set, measured before/after effect of feedback on quality |
| Frontend (Next.js) | NOT STARTED | node 26 / npm available |
| Docker Compose (db only) | IMPLEMENTED | `docker compose up -d db` works locally; no backend/frontend images yet |
| GitHub Actions backend workflow | IMPLEMENTED, UNVERIFIED | .github/workflows/backend.yml has never run; do not treat CI as passing until a run is green |
