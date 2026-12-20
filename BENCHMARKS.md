# BENCHMARKS

Measured by `scripts/run_baseline_eval.py --methods all` (2026-12-20); stored in the `experiments` table
(ids 13-36) and `evaluations/reports/eval-*`. Metrics are over dev+val queries only; the **test split has never been run**.
Older keyword-only runs (experiments 1-12, `baseline-*` reports) are superseded but kept for history.

## Read this first
- Labels are **derived from a rubric, 0 human-reviewed**. Jobs, queries and rubric were all written by the same AI
  assistant. Results test plumbing and known failure modes, not real-world quality.
- **n is small**: 7 structured and 21 natural answerable queries (a profile with no relevant job is excluded from
  means). No significance tests were run. Treat differences under ~0.1 as noise.
- Natural-query wording matters a lot (v1 natural P@5 went 0.89 -> 0.41 when one phrasing became three).
- Jobs are short (max 159 tokens; MiniLM truncates at 256): **no truncation happened here, but real postings are longer.**
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (384-d, CPU, sentence-transformers 6.3.0, torch 2.16).
  Exact cosine scan (no HNSW; 158-job pool). Hybrid = RRF over the top-50 of FTS and semantic.
- R@10 ceiling = best possible recall@10 given the number of relevant jobs.

## Results (top-10, all dev+val queries)
### v2 (experiment ids in last column)

| queries | method | n | P@1 | P@5 | P@10 | R@10 (ceiling) | MRR | NDCG@5 | NDCG@10 | ineligible@5 | exp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| structured | BM25 (in-memory) | 7 | 1.000 | 1.000 | 0.986 | 0.473 (0.487) | 1.000 | 0.901 | 0.922 | 0.475 | 25 |
| structured | PostgreSQL FTS | 7 | 1.000 | 0.943 | 0.914 | 0.430 (0.487) | 1.000 | 0.798 | 0.834 | 0.400 | 26 |
| structured | Semantic (MiniLM, pgvector) | 7 | 1.000 | 1.000 | 0.957 | 0.448 (0.487) | 1.000 | 0.908 | 0.919 | 0.525 | 27 |
| structured | Hybrid FTS+semantic RRF k=10 | 7 | 1.000 | 0.971 | 0.929 | 0.444 (0.487) | 1.000 | 0.887 | 0.880 | 0.400 | 28 |
| structured | Hybrid FTS+semantic RRF k=60 | 7 | 1.000 | 0.971 | 0.929 | 0.444 (0.487) | 1.000 | 0.907 | 0.890 | 0.450 | 29 |
| structured | Hybrid FTS+semantic RRF k=100 | 7 | 1.000 | 0.971 | 0.929 | 0.444 (0.487) | 1.000 | 0.907 | 0.890 | 0.450 | 30 |
| natural | BM25 (in-memory) | 21 | 0.905 | 0.762 | 0.695 | 0.296 (0.487) | 0.929 | 0.608 | 0.587 | 0.365 | 31 |
| natural | PostgreSQL FTS | 21 | 0.905 | 0.762 | 0.700 | 0.301 (0.487) | 0.933 | 0.588 | 0.563 | 0.400 | 32 |
| natural | Semantic (MiniLM, pgvector) | 21 | 0.714 | 0.762 | 0.695 | 0.296 (0.487) | 0.789 | 0.569 | 0.558 | 0.433 | 33 |
| natural | Hybrid FTS+semantic RRF k=10 | 21 | 0.952 | 0.829 | 0.743 | 0.319 (0.487) | 0.976 | 0.652 | 0.627 | 0.458 | 34 |
| natural | Hybrid FTS+semantic RRF k=60 | 21 | 0.952 | 0.819 | 0.724 | 0.304 (0.487) | 0.962 | 0.659 | 0.625 | 0.475 | 35 |
| natural | Hybrid FTS+semantic RRF k=100 | 21 | 0.952 | 0.819 | 0.724 | 0.304 (0.487) | 0.962 | 0.659 | 0.624 | 0.467 | 36 |

### v1 (experiment ids in last column)

| queries | method | n | P@1 | P@5 | P@10 | R@10 (ceiling) | MRR | NDCG@5 | NDCG@10 | ineligible@5 | exp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| structured | BM25 (in-memory) | 7 | 1.000 | 1.000 | 1.000 | 0.438 (0.438) | 1.000 | 1.000 | 1.000 | 0.175 | 13 |
| structured | PostgreSQL FTS | 7 | 1.000 | 1.000 | 1.000 | 0.438 (0.438) | 1.000 | 1.000 | 1.000 | 0.450 | 14 |
| structured | Semantic (MiniLM, pgvector) | 7 | 1.000 | 1.000 | 1.000 | 0.438 (0.438) | 1.000 | 0.972 | 0.982 | 0.275 | 15 |
| structured | Hybrid FTS+semantic RRF k=10 | 7 | 1.000 | 1.000 | 1.000 | 0.438 (0.438) | 1.000 | 0.989 | 0.993 | 0.375 | 16 |
| structured | Hybrid FTS+semantic RRF k=60 | 7 | 1.000 | 1.000 | 1.000 | 0.438 (0.438) | 1.000 | 1.000 | 0.995 | 0.300 | 17 |
| structured | Hybrid FTS+semantic RRF k=100 | 7 | 1.000 | 1.000 | 1.000 | 0.438 (0.438) | 1.000 | 1.000 | 1.000 | 0.300 | 18 |
| natural | BM25 (in-memory) | 21 | 0.524 | 0.410 | 0.400 | 0.171 (0.438) | 0.548 | 0.415 | 0.420 | 0.086 | 19 |
| natural | PostgreSQL FTS | 21 | 0.476 | 0.467 | 0.438 | 0.193 (0.438) | 0.508 | 0.480 | 0.467 | 0.357 | 20 |
| natural | Semantic (MiniLM, pgvector) | 21 | 0.667 | 0.638 | 0.643 | 0.280 (0.438) | 0.753 | 0.593 | 0.612 | 0.242 | 21 |
| natural | Hybrid FTS+semantic RRF k=10 | 21 | 0.619 | 0.543 | 0.552 | 0.236 (0.438) | 0.710 | 0.560 | 0.560 | 0.317 | 22 |
| natural | Hybrid FTS+semantic RRF k=60 | 21 | 0.571 | 0.486 | 0.538 | 0.226 (0.438) | 0.667 | 0.519 | 0.546 | 0.300 | 23 |
| natural | Hybrid FTS+semantic RRF k=100 | 21 | 0.571 | 0.495 | 0.552 | 0.233 (0.438) | 0.676 | 0.525 | 0.555 | 0.292 | 24 |

*structured* = role phrase + skills; *natural* = 3 hand-written first-person statements per profile.
*ineligible@5* = share of top-5 results labelled INELIGIBLE for that profile.

## What this shows
1. **Hybrid beat both keyword methods on v2 natural queries**: NDCG@10 0.625 (k=60) vs 0.563 FTS / 0.587 BM25;
   P@5 0.819 vs 0.762; MRR 0.962 vs 0.93. Semantic alone did not beat keywords on v2 (NDCG@10 0.558).
   With n=21 and no significance test this is suggestive, not established.
2. **On v1 natural queries semantic alone was best** (NDCG@10 0.612 vs 0.467 FTS, 0.420 BM25) and hybrid fell in between
   (0.546): v1 texts share little vocabulary with the queries, so keyword evidence added noise to the semantic ranking.
   So neither "hybrid always wins" nor "semantic always wins" holds on this data.
3. **Structured queries**: all methods are near the ceiling; BM25 is best on v2 NDCG@10 (0.922 vs hybrid 0.890).
   Semantic search does not help when the query already uses the title's words.
4. **RRF k barely matters** here (k=10/60/100: NDCG@10 0.627/0.625/0.624 on v2 natural; 0.560/0.546/0.555 on v1 natural).
   Default stays 60. k was not tuned on a separate split.
5. Semantic and hybrid return ineligible jobs as freely as keyword search (ineligible@5 0.43-0.53 on v2): eligibility
   must remain its own stage. A no-relevant-job profile still receives 10 results from every method.
6. Scenario F, `v2-901` (misleading "Backend" title, AI-assistant content), rank for AI profiles (pool of ~158):
   natural queries: FTS 48 / 139 / not matched; semantic 1 / 19 / 38; hybrid 14 / 42 / 55.
   Structured query: FTS 97, semantic 143, hybrid not in top-50 pool. Semantic fixes it for intent-style queries and
   nothing fixes it for keyword-style ones. Hybrid inherits the depth-50 cut-off.
7. recall@10 >= 0.85 is unreachable (ceiling ~0.44-0.49).

## Latency (v2, natural queries, 480 samples each; in-process; cold query-embedding every call)
| dataset / queries / method | n | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|
| v2 / natural / BM25 (in-memory) | 480 | 0.5 | 0.9 | 1.0 |
| v2 / natural / PostgreSQL FTS | 480 | 5.2 | 7.5 | 8.9 |
| v2 / natural / Semantic (MiniLM, pgvector) | 480 | 45.6 | 79.7 | 171.0 |
| v2 / natural / Hybrid FTS+semantic RRF k=10 | 480 | 50.7 | 90.3 | 166.7 |
| v2 / natural / Hybrid FTS+semantic RRF k=60 | 480 | 50.4 | 91.0 | 187.4 |
| v2 / natural / Hybrid FTS+semantic RRF k=100 | 480 | 53.1 | 107.7 | 174.3 |

Windows 11, Intel CPU (no GPU), Python 3.12.10, Postgres 16 in Docker on the same machine, 158-job pool.
Query embedding is ~all of the semantic cost (the pgvector scan over 158 rows is negligible). p99 includes
outliers; run-to-run variation is several-fold. **Not a scale result - no 1k/10k benchmark exists yet.**
Index build: 282 jobs embedded in ~17 s total (CPU, batch 32).

## Reproducibility
Two further v2 runs produced identical metrics and rankings for all 12 configurations (latency excluded).
Embedding and indexing are idempotent (re-run: 161 skipped, 0 embedded).


---
# Ranking stage (experiments 37-41, 2026-12-20)
`scripts/run_ranking_eval.py` - dataset v2, dev+val, 24 natural queries (3 per profile; 8 profiles in dev+val),
labels **derived**, test split not used. Retrieval = hybrid FTS+semantic RRF with adaptive depth.
List relevance = label relevance only when the pair is ELIGIBLE, active and not a duplicate copy (a topically perfect
but ineligible job counts as wrong). Threshold chosen on **dev only** (abstention-aware F1) = **0.50**.

| stage (all dev+val) | P@5 | NDCG@10 | MRR | ineligible@5 | hard-constraint violations | mean list length | correct abstention |
|---|---|---|---|---|---|---|---|
| R0 hybrid retrieval only | 0.419 | 0.375 | 0.616 | 0.475 | 100% of queries | 10.0 | 0/3 |
| R1 + eligibility filter | 0.676 | 0.635 | 0.940 | 0.000 | 0% | 10.0 | 0/3 |
| R2 + feature ranking | 0.790 | 0.791 | 1.000 | 0.000 | 0% | 10.0 | 0/3 |
| R3 + threshold 0.50 + max 2/company | 0.790 | 0.745 | 1.000 | 0.000 | 0% | 6.3 | 3/3 |
| R2x ablation: R2 without the skill-overlap feature | 0.619 | 0.623 | 1.000 | 0.000 | 0% | 10.0 | 0/3 |

(correct abstention = queries of the profile with no relevant job that returned an empty list; 3 queries, 1 profile.
False abstention: 0 for every stage.)

## What this shows
1. **Eligibility filtering is the biggest single fix**: ineligible@5 0.475 -> 0.000 and NDCG@10 0.375 -> 0.635.
   Hard-constraint violations are 0 in R1-R3 *by construction* and are measured against labels my own rubric produced, so
   this confirms the pipeline wiring (and that the engine agrees with the rubric), not independent correctness.
2. **Feature ranking helps (NDCG@10 0.635 -> 0.791), but mostly through one feature**: removing the skill-overlap feature
   drops NDCG@10 to 0.623, below plain retrieval order. The label rubric *also* uses skill overlap, so that part of the
   gain is circular and should not be read as real-world benefit. The semantic features alone (project + interest) did not
   improve on retrieval order.
3. **Threshold trades list quality for abstention**: at 0.50 NDCG@10 falls 0.791 -> 0.745 and lists shrink 10 -> 6.3, but
   the zero-relevant profile correctly returns nothing (category NO_RELEVANT_JOBS). Sweep (dev F1 / val F1 / empty lists):
   0.00: 0.705/0.351/0 - 0.30: 0.719/0.518/1 - 0.35: 0.749/0.851/3 - 0.50: 0.818/0.913/3 - 0.70: 0.486/0.841/6
   (at 0.70, 3 of the 6 empty lists are false abstentions). Val F1 is dominated by the single zero-match profile.
   Full sweep: `evaluations/reports/rank-v2-threshold-sweep-*.csv`.
4. **Verification queue**: 3 queries (the remote-only profile) had 32 queued items, all 32 labelled NEEDS_VERIFICATION.
5. **Missing-data policy** (unknown feature = 0): mean share of weight backed by known data in R3 output = 0.98;
   in R3 output 0% of recommended jobs had an unknown skill feature versus 18.8% in R2x, which suggests the threshold
   screens out jobs that list no skills at all (26% of recommendable pairs). Not isolated by an experiment - a possible bias.
6. Retrieval depth: adaptive over-fetch widened beyond 50 only in unit tests; its effect on these queries was not measured.

## Latency (ms per query incl. cold query + profile embeddings; one run right after a Docker restart, so noisy)
R0 p50 108 / p95 809; R1 313 / 991; R2 264 / 461; R3 243 / 400; R2x 210 / 670. An earlier dry run measured R0 p50 45,
R1 163, R2 159, R3 176. Treat as 50-300 ms on this laptop, not a stable figure.


---
# Explanations (experiment 42, 2026-12-20)
`scripts/run_explanation_eval.py` - template explanations for every recommended or queued job in the 24 dev+val
queries of dataset v2 (184 explanations, 961 claims; 1 unmeasured provider: **no LLM was run**, so nothing here says
anything about LLM explanation quality). Labels derived; test split unused.

| measure | result | note |
|---|---|---|
| template claims rejected by the independent validator | 0 / 961 | the validator re-checks excerpts, offsets, candidate values, skill levels |
| unknown-field disclosure | 140 / 140 | every NULL graduation/remote/skills field appears as an explicit UNKNOWN claim |
| consistency (two generations identical) | 184 / 184 | deterministic |
| available with LLM disabled | 184 / 184 | fallback_reason `llm_disabled` |
| generate + validate latency | p50 0.55 ms, p95 0.93 ms | CPU, single thread |

Adversarial check - **deliberately constructed** corruptions of valid claims, each fed to the validator:
shifted offsets 684/684 rejected, fabricated excerpt 684/684, flipped mandatory/preferred 394/394, invented candidate skill
330/330, wrong candidate value 116/116, hiring-probability wording 961/961.
These show each rule fires; because the same author wrote the mutations and the rules they do **not** estimate how often
a real LLM's mistakes would be caught. 100% here is expected, not a quality claim.

Spec target "grounded explanation rate >= 95%" is trivially met by template text and untested for LLM text.


---
# Preference memory (experiment 43, 2026-12-20)
`scripts/run_memory_eval.py`. Deterministic: no LLM. **54 scenarios and the parser were written by the same AI
assistant**, and the expected outcomes are the author's intent (not human-reviewed), so the first block is a
regression suite, not evidence of generalisation.

| measure | result |
|---|---|
| scenario pass rate (outcome class per turn + exact final live preferences + retention + probes + undo) | 54 / 54 |
| preference retention (unaffected preferences surviving the last change), 11 scenarios | 100% |
| contradiction handling (6 scenarios with a conflict: state left as intended) | 6 / 6 |
| job-verdict probes (INCLUDE / EXCLUDE / VERIFY under the preferences) | 20 / 20 |

Spec target "at least 50 preference-change scenarios": met (54), but authored by the implementer.

**Paraphrase robustness** (24 statements written to avoid the parser's patterns):
**4 truly understood, 2 correctly left unchanged, 18 unparsed (safe), 0 wrong parses** after the F004 fixes
(before the fixes: 3 wrong parses). The rule-based grammar understands only a small share of natural phrasing.

**Role taxonomy** (keyword classifier, used to evaluate "AI roles" style preferences against jobs): primary family
matches the generator's ground truth for 147 / 158 v2 jobs (93.0%), any-overlap 96.8%. Weakest: backend 78%,
frontend 88%. Misses are mostly generic-title or vocabulary-gap jobs and the deliberately misleading-title cases.
The keyword lists were written after reading the v2 text pools, so this is optimistic.

Pipeline tie-in (tests, not a benchmark): under `require remote`, an on-site Bengaluru AI job is excluded without the
exception and included with it, an on-site frontend job stays excluded, and a forgotten exception stops applying.


---
# LLM adapters - what is and is not measured (2026-12-20)
**No LLM was called.** No API key for Gemini/OpenAI-compatible services was available, Ollama is not installed, and
the machine could not reach the network when last tested. Everything below was verified against mock HTTP transports
that mimic each vendor's request/response shape; the shapes come from my knowledge of the public APIs and were not
re-checked against live servers.

| verified (mock) | detail |
|---|---|
| request shapes, auth header, JSON mode, system prompt | OpenAI-compatible, Gemini (key in header, not URL), Ollama |
| error mapping | 401/403 -> auth, 400/404 -> bad request, 429 -> rate limit (Retry-After honoured, capped), 5xx/connect -> unavailable, timeout, 200-but-unusable (empty, blocked, truncated JSON) -> bad response |
| reliability | bounded retries with exponential backoff + jitter, no retry on non-retryable errors, circuit breaker open/half-open/close, usage + optional cost accounting |
| privacy | API key absent from repr, exceptions, logs and URLs; prompts and provider bodies never logged or echoed |
| safety of LLM output | closed vocabularies, grounding in the user's words, hard/destructive intents held as *pending confirmation*, fallback to rules/template on any failure, injection text cannot apply changes |

Run `python scripts/run_llm_eval.py` with a provider configured to measure paraphrase understanding, wrong-apply rate,
grounded-claim rate, fallback rate, latency, tokens and cost. Without a provider it prints "NOT RUN" and records nothing.
`--selftest` exercises the plumbing against a mock and is labelled as not a measurement.
