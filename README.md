# MatchLens

*Understand the match.* Explainable job/internship recommendation engine (work in progress).

See PROGRESS.md for the honest current state and TASKS.md for the checklist.

## Run
```
cd backend
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m uvicorn app.main:app --reload
```

## Status
Backend core only (eligibility, ingestion, retrieval, ranking, explanations, evaluation harness). No frontend, auth, API endpoints for these modules, or LLM provider adapters yet. See TASKS.md, BENCHMARKS.md and KNOWN_LIMITATIONS.md for exact status and caveats. All evaluation labels are derived (not human-reviewed) and all data is synthetic.
