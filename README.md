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

## Run the API
```
docker compose up -d db
cd backend
.venv\Scripts\alembic upgrade head
.venv\Scripts\python -m uvicorn app.main:app --reload     # http://127.0.0.1:8000/api/docs
```
See docs/api/README.md for the endpoint list and auth model.
