# LEARNING GUIDE

## Milestone 1 â€” core algorithms
Files: `backend/app/retrieval/rrf.py`, `retrieval/bm25.py`, `eligibility/engine.py`, `evaluations/metrics.py`.

### Reciprocal Rank Fusion (RRF)
score(d) = sum over rankers of 1/(k + rank). Ranks start at 1.
Keyword ranks a,b,c; semantic ranks b,c,d; k=60:
- b = 1/62 + 1/61 = 0.0325 (wins: both lists like it)
- a = 1/61 = 0.0164, c = 1/63 + 1/62 = 0.0320, d = 1/63 = 0.0159.
Small k makes rank-1 dominate; large k flattens differences and rewards agreement.
(`test_rrf_k_changes_ordering` shows it.)

### Eligibility
Three states, pure functions, no LLM. Key idea: *unknown is not false*. Read `_conflict()`:
low-confidence extraction cannot reject a job.

### NDCG
gain = 2^rel âˆ’ 1, discount = 1/log2(rank+1), divide by the best possible ordering.

## Exercises (optional)
1. Add a `start_date` rule to `eligibility/engine.py` with 3 tests.
2. Implement MAP@k in `metrics.py` and test it by hand.
3. Find a k where the RRF example's top result changes.

## Milestone 3 — ingestion
Files: `ingestion/normalize.py`, `extraction/rules.py`, `ingestion/importer.py`.
- **Idempotency** = decide record identity first (`_import_one`), then make the write a no-op when nothing changed (content hash).
- **Savepoints**: `session.begin_nested()` lets one bad record roll back alone while the run continues.
- **Real bug found**: `ingestion_runs.status` was VARCHAR(16) but 'completed_with_errors' is 20 chars; Postgres rejected the run summary. Fixed with migration 48cfa9090f2e. Lesson: schema limits need tests with realistic values.
- **Real bug found**: I first matched by URL/content hash even when an external_id existed, so a re-listed duplicate was silently treated as 'unchanged'. Tests `test_exact_duplicate_linked_not_deleted` and the expiry test caught it.
- Exercises: (1) add a `salary range` extractor that records min/max but never sets fixed pay; (2) add a duplicate-candidate rule using skill overlap; (3) make `expire_jobs` also invalidate recommendation caches once they exist.

## Milestone 4 — baseline evaluation
Files: `evaluations/runner.py`, `scripts/run_baseline_eval.py`, `BENCHMARKS.md`.
- **Recall ceiling**: recall@k <= k / (#relevant). A 'low' recall can be the best possible. Always print the ceiling.
- **Saturation**: a metric at 1.000 means the test is too easy, not that the system is perfect. My first run scored P@10 = 1.000 for everything; the cause was label/title circularity, so I added a natural-language query set.
- **Unanswerable queries** (no relevant docs) must be excluded from recall/MRR means or reported separately, otherwise they silently skew averages.
- Exercises: (1) add MAP@k to runner.py with a hand-computed test; (2) change the PG query from OR to AND and compare P@5/coverage; (3) write 3 new natural queries for one profile and see which method breaks first.

## Milestone 5 — harder dataset
- **Why a harder set**: a metric only means something if a weaker method can score lower. v1 gave 1.000 to everything.
- **Suspicious numbers are bugs until proven otherwise**: FTS P@1 = 0.14 looked like 'FTS is bad'; it was an unscoped query (F002). Look at the actual top results before explaining a number.
- **Query-set variance**: one wording gave P@5 0.89, three wordings gave 0.41. Always evaluate several phrasings.
- Exercises: (1) add a v2 `adversarial` tag set whose queries share *no* tokens with their relevant jobs; (2) write a DB-backed test for pool scoping (F002 TODO); (3) hand-label 20 pairs from annotation_candidates.csv for v2 and compare with derived labels.

## Milestone 6 — embeddings & hybrid
Files: `embeddings/service.py`, `embeddings/indexer.py`, `retrieval/search.py`, `retrieval/rrf.py`.
- **Embedding** = text -> 384 numbers; related meanings land close. With L2-normalised vectors cosine similarity = dot product; pgvector's `<=>` returns distance = 1 - cosine.
- **Why hybrid**: keyword rewards shared words, semantic rewards shared meaning. RRF merges *ranks*, so no score normalisation is needed. Worked example for one doc: FTS rank 3, semantic rank 1, k=60 -> 1/63 + 1/61 = 0.0323.
- **Staleness**: each vector stores the job's content_hash; `index_jobs` recomputes only rows whose hash changed (`test_index_is_idempotent_and_detects_staleness`).
- **Lesson from the numbers**: the best method flipped between v1 and v2. Never conclude from one dataset.
- Exercises: (1) add a `responsibilities` section embedding and compare; (2) vary hybrid depth 20/50/100 and plot NDCG; (3) add an HNSW index and compare exact vs approximate recall; (4) compute a bootstrap confidence interval for the hybrid-vs-FTS NDCG gap.

## Milestone 7 — ranking stage
Files: `ranking/config.py` (weights), `ranking/features.py` (pure feature math), `ranking/pipeline.py` (orchestration), `ranking/zero_match.py`.
- **Order of operations is the safety property**: eligibility runs *before* scoring, so no score can resurrect an ineligible job (`test_ineligible_never_recommended_even_when_most_similar`).
- **Score = sum(weight_i x feature_i)** over known features; unknown features add 0. Worked example: technical 0.5, others unknown -> 0.30 x 0.5 = 0.15 and coverage 0.30.
- **Ablate before you believe**: the R2x run showed most of the ranking gain came from the one feature the labels share. Ask 'which part of this result could be circular?'
- **Threshold = precision/recall dial**: see the sweep table; 0.70 empties 3 lists that should not be empty.
- Exercises: (1) add a synonym map (e.g. 'k8s'->'kubernetes') in the technical feature and test it; (2) change freshness half-life to 30 days and see which rankings move; (3) add a `max_per_family` diversity cap; (4) implement `PREFERENCES_TOO_RESTRICTIVE` by passing a flag from a hard-preference check.

## Milestone 8 — grounded explanations
Files: `explanations/validator.py` (read this first), `template.py`, `service.py`.
- **Generate and verify are separate code paths.** The validator never asks the generator what it meant; it re-slices `job.text[start:end]` and compares.
- **Fallback chain**: LLM output -> parse -> validate -> if nothing survives -> template. Every failure mode has a named `fallback_reason`.
- **Prompt injection**: job text is data. It is fenced in the prompt, never echoed by the template, and probability language is rejected even if the quote is real.
- **Honest limit (F003)**: evidence can be true while the sentence around it is misleading.
- Exercises: (1) add a claim type for `min_experience` with its own mutation test; (2) make the validator reject a `why_matches` claim whose text names a skill absent from its excerpt; (3) add a `compare_jobs` function that diffs two explanations' missing-skill sets.

## Milestone 9 — preference memory
Files: `memory/model.py` (read `apply` and `evaluate`), `memory/extractor.py`, `memory/store.py`.
- **State machine, not a prompt**: all changes go through `apply(prefs, intent, ...) -> new prefs + Change records`. Because it is pure, 54 scenarios run in milliseconds and an LLM can never write state directly.
- **Exceptions**: "remote only" + "Bengaluru is fine for AI roles" becomes `require remote` + `exception(remote, when location=Bengaluru & role_family=ai)`; the job is excluded unless every `when` condition is *known* true.
- **Undo** = restore each version row's `before` snapshot, recorded as its own change set, so history stays append-only.
- **Concurrency**: `pg_advisory_xact_lock(7001, user_id)` makes two simultaneous statements for one user run one after the other (`test_concurrent_updates_are_serialised_and_none_is_lost`).
- **Evaluation lesson (F004)**: tests written by the parser's author pass 100%; 24 paraphrases exposed 3 dangerous misparses. Always test with wording the code was not built around.
- Exercises: (1) add a `priority` field and make `prefer` matches add a small ranking boost; (2) support lists ("remote or hybrid") as two soft preferences; (3) add redo; (4) add a profile-fact intent for 'I graduate in 2029'.

## Milestone 10 — LLM adapters
Files: `llm/base.py` (ResilientProvider), `llm/adapters.py`, `memory/llm_extractor.py`.
- **Layering**: adapter = one attempt and typed errors; wrapper = retries/backoff/breaker. Test the wrapper with a scripted fake and an injected `sleeper` so tests never wait.
- **Retry only what can succeed later**: timeouts/5xx/429 yes; 401/400/bad JSON no. Backoff `base * 2^(n-1)` with jitter; a 429 `Retry-After` overrides it (capped).
- **LLM as proposer**: closed vocabularies + 'is this actually in the user's sentence?' grounding + human confirmation for anything hard. This is the answer to 'what stops the model from changing my data?'.
- **Honesty about testing**: mocks prove our handling of the documented shapes, not that the vendor matches them.
- Exercises: (1) add a `max_total_tokens` budget to ResilientProvider that refuses calls once exceeded; (2) add a fourth provider; (3) make the explanation prompt ask for JSON-schema output and validate with pydantic before the evidence validator; (4) run `run_llm_eval.py` against a local Ollama model and record the result in BENCHMARKS.md.

## Milestone 11 — API and auth
Files: `api/deps.py` (read `current_session` first), `api/routes/auth.py`, `api/routes/recommendations.py`, `main.py`.
- **Auth flow**: random token -> store only its hash -> cookie (HttpOnly) -> each request hashes the cookie and looks up a live, unrevoked, unexpired row.
- **Why CSRF header + SameSite**: browsers will not add a custom header on a cross-site form post; Bearer tokens are not sent automatically so need no header.
- **Isolation**: every query is scoped by `user.id`; `_own_rec` returns the same 404 for 'not yours' and 'does not exist' so ids cannot be probed.
- **Dependency overrides** (`app.dependency_overrides`) are how the tests swap the DB, settings and embedder without monkeypatching.
- **Debug lesson**: FastAPI's handler for its own HTTPException missed routing 404/405 (Starlette's base class); the test for the error envelope caught it.
- Exercises: (1) add `POST /auth/change-password` that revokes other sessions; (2) add an `idempotency-key` header to `generate`; (3) move the rate limiter to Postgres or Redis; (4) add `GET /recommendations/{id}/feedback` stubs only after designing the feedback scopes.

## Milestone 12 — feedback
Files: `feedback/policy.py` (the whole policy in ~100 lines), `api/routes/feedback.py`.
- **Scope is a design decision**: every action maps to (classification, hides?, counts toward drift?). Change one row in `SPECS` and the API, analytics and tests follow.
- **Drift guard**: thresholds + a time window + 'distinct jobs' counting (repeating one job three times is still one job).
- **Invariants beat anecdotes**: the admin summary computes 'dismissed jobs that reappeared in a later run' with one SQL query; it must be 0.
- Exercises: (1) make `already_applied` hide the job *and* its duplicates (follow duplicate_of_id); (2) add a `snooze` action with its own default expiry; (3) use `interested` as a small ranking boost and measure on the derived labels whether anything changes; (4) write a script that turns an exported regression case into a row of the evaluation set.
