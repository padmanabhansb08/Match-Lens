# MatchLens API (v0.1, `/api/v1`)
Interactive docs: run the server and open `/api/docs` (OpenAPI at `/api/openapi.json`).

```
cd backend
.venv\Scripts\python -m uvicorn app.main:app --reload
```

## Authentication
* `POST /auth/register`, `POST /auth/login` -> sets an **HttpOnly, SameSite=Lax** cookie `ml_session` and returns the
  same opaque token in the body (`Authorization: Bearer <token>` also works). Tokens are random 256-bit values; only their
  SHA-256 is stored. Sessions last 7 days and can be revoked (`POST /auth/logout`).
* Passwords: argon2id (argon2-cffi), 10-128 chars. Login errors are identical for unknown email and wrong password.
* **CSRF**: cookie-authenticated requests that change state must send `X-Requested-With: matchlens`. Bearer requests do not.
* Rate limits (in-process, per client IP / per user): register 5/h, login 10/min (+5/min per email), search 60/min,
  generate 20/min, explanation 60/min, export 5/h. 429 responses carry `Retry-After`.
* Set `MATCHLENS_COOKIE_SECURE=true` behind https. Admin rights are granted only with `scripts/make_admin.py`.

## Errors
Every failure: `{"error": {"code", "message", "request_id", "details"?}}` - validation errors list field names and
messages only (submitted values are never echoed). Bodies over 1 MB -> 413.

## Endpoints (40)
| area | endpoints |
|---|---|
| system | `GET /health`, `/ready` (DB hard dependency; embeddings/LLM reported as degraded), `/version` |
| auth | `POST /auth/register`, `/auth/login`, `/auth/logout`; `GET /auth/me` |
| profile | `POST /profiles`, `GET/PATCH /profiles/me` (each save writes a profile version) |
| memory | `GET /profiles/preferences[?include_inactive]`, `PATCH /profiles/preferences` (natural-language statement), `POST .../confirm`, `GET .../history`, `POST .../undo`, `DELETE .../preferences?confirm=true` (permanent) |
| jobs | `GET /jobs` (pagination, filters, whitelisted sort), `GET /jobs/search?method=keyword|semantic|hybrid`, `GET /jobs/{id}`, `GET /jobs/{id}/versions`, `POST /jobs/import` (admin) |
| recommendations | `POST /recommendations/generate`, `GET /recommendations[?run_id]`, `GET /recommendations/{id}`, `.../explanation`, `.../evidence`, `POST /recommendations/compare`, `GET /recommendations/diagnostics` |
| evaluations (read-only) | `GET /evaluations/experiments`, `/experiments/{id}`, `/compare?ids=1,2` |
| feedback | `POST /feedback`, `GET /feedback`, `DELETE /feedback/{id}` (undo), `GET /feedback/suggestions`; admin: `GET /feedback/admin/summary`, `PATCH /feedback/admin/{id}/resolve`, `POST /feedback/admin/{id}/regression-case` |
| account | `GET /account/export`, `DELETE /account` (password + `confirm: "DELETE"`) |

## Behaviour worth knowing
* A recommendation response separates `recommended`, `verification_queue` (unknown eligibility) and
  `excluded_ineligible` (with the blocking rule and evidence). `funnel` distinguishes corpus-wide counts from counts
  for the retrieved candidate pool. An empty list always carries `zero_match_category` and `why_empty`;
  `RETRIEVAL_FAILURE` / `DATA_SOURCE_FAILURE` are flagged `is_system_problem` in diagnostics.
* If the embedding model cannot load, search falls back to keyword (`degraded` is set) and recommendations run keyword-only
  with semantic features marked unknown (`degraded: ["semantic_unavailable"]`).
* An LLM is optional (`MATCHLENS_LLM_*`). LLM-proposed hard preference changes come back as `pending_confirmation`
  and change nothing until `POST /profiles/preferences/confirm`.
* Another user's recommendation ids return 404, identical to a non-existent id.

## Not implemented yet (spec endpoints)
`POST /profiles/resume`, `POST /jobs/ingest` (URL fetching needs an SSRF-safe fetcher), `/conversations*`,
`POST /evaluations/run`, `GET /evaluations/failures`, `POST /evaluations/annotations`.

## Feedback semantics
* Actions: save, interested, dismiss, not_interested, already_applied, expired_job, duplicate_listing,
  incorrect_recommendation, incorrect_eligibility, incorrect_explanation, wrong_location, wrong_technology,
  wrong_experience_level, other. Each is classified (positive signal / item rejection / ranking, eligibility or
  explanation failure / data quality) by `app/feedback/policy.py`.
* Hiding actions remove **that job** from this user's later recommendations (`funnel.dismissed`); `scope: "temporary"`
  makes the hide expire (default 14 days). `DELETE /feedback/{id}` restores it. Saving never hides a job.
* A rejection never edits preferences. After >=3 distinct jobs of one role family (>=2 for a location or technology)
  within 30 days the API *suggests* a soft `avoid` preference; it is applied only via `POST /profiles/preferences/confirm`.
* Failure reports (eligibility, explanation, expired, duplicate) are triage items for admins. Demo accounts are marked
  `is_test_data` server-side and excluded from admin analytics unless `include_test=true`.
* A regression case can be exported only if the reporting user ticked `consent_share`; it carries the job text, coarse
  candidate facts and the system decision, never user id/email.
