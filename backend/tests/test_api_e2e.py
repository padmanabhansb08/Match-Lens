"""HTTP-level tests against the real test database (FastAPI TestClient). The embedder is the TEST-ONLY
hashing embedder, the LLM is disabled; these tests check auth, isolation, validation, control flow and
invariants, not relevance quality."""
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text, update
from sqlalchemy.orm import Session

from app.api.deps import services as services_dep
from app.api.deps import settings_dep
from app.core.config import Settings
from app.core.db import get_db
from app.core.ratelimit import limiter
from app.embeddings.indexer import index_jobs
from app.embeddings.service import CachedEmbedder, HashingEmbedder
from app.ingestion.importer import import_jobs
from app.main import app
from app.models.tables import Company, Experiment, Job, JobSource, User, UserSession

URL = "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens_test"
try:
    engine = create_engine(URL, pool_size=5)
    with engine.connect() as c:
        ok = c.execute(text("select 1 from information_schema.tables where table_name='user_sessions'")).scalar()
except Exception:  # noqa: BLE001
    ok = None
pytestmark = pytest.mark.skipif(not ok, reason="test DB missing/not migrated")

PW = "correct-horse-battery"
H = {"X-Requested-With": "matchlens"}
NOW = datetime.now(UTC)
PUB = "2026-12-01T00:00:00+00:00"
TAG = "apitest-" + uuid.uuid4().hex[:8]
SRC, SRC_BAD = f"{TAG}-main", f"{TAG}-bad"


def jb(i, title, desc, loc="Bengaluru, India", co=None):
    return {"external_id": f"j{i}", "company": co or f"apitestco{i}", "title": title, "published_at": PUB,
            "location": loc, "description": f"About the role\n{desc}\n\nRequirements:\nPython"}


MAIN_JOBS = [
    jb(1, "AI Engineering Intern", "Build LLM assistants and retrieval pipelines. Open to students graduating in 2029. "
       "This is a hybrid role with three days in the office."),
    jb(2, "Data Science Intern", "Analyse data with pandas and dashboards. Open to students graduating in 2029. "
       "This is a hybrid role with three days in the office."),
    jb(3, "AI Platform Intern", "Build LLM assistants and retrieval pipelines. Open to students graduating in 2029. "
       "This is an on-site role in our office."),
    jb(4, "AI Remote Intern", "Build LLM assistants and retrieval pipelines. Open to students graduating in 2029. "
       "This is a fully remote role.", loc="Remote"),
    jb(5, "AI Legacy Intern", "Build LLM assistants and retrieval pipelines. Only students graduating in 2027 "
       "are eligible. This is a hybrid role with three days in the office."),
    jb(6, "AI Maybe Remote Intern", "Build LLM assistants and retrieval pipelines. Open to students graduating in "
       "2029. Remote work is possible only as an exception, case by case."),
] + [{"external_id": f"pad{i}", "company": f"apitestpad{i}", "title": "Filler Intern", "published_at": PUB,
      "location": "Pune, India", "description": f"Unrelated filler role {i} about accounting ledgers."}
     for i in range(25)]
BAD_JOBS = [jb(100 + i, "AI Intern", "Build LLM assistants. Only students graduating in 2027 are eligible. "
               "This is a hybrid role in the office.") for i in range(25)]


class FakeServices:
    def __init__(self, emb):
        self.emb, self.llm_error, self._emb = emb, None, emb

    def embedder(self, s):
        return self.emb

    def llm(self, s):
        return None


def _purge() -> None:
    """Remove everything this module creates (also leftovers from earlier crashed runs)."""
    with Session(engine) as s, s.begin():
        s.query(User).filter(User.email.like("apitest-%")).delete(synchronize_session=False)
        ids = [r[0] for r in s.execute(text("select id from job_sources where name like 'apitest-%'"))]
        if ids:
            s.execute(text("delete from ingestion_runs where source_id = any(:ids)"), {"ids": ids})
            s.query(Job).filter(Job.source_id.in_(ids)).delete(synchronize_session=False)
            s.query(JobSource).filter(JobSource.id.in_(ids)).delete(synchronize_session=False)
        for pat in ("apitestco%", "apitestpad%"):
            s.query(Company).filter(Company.normalized_name.like(pat)).delete(synchronize_session=False)


@pytest.fixture(scope="module", autouse=True)
def corpus():
    _purge()
    with Session(engine) as s, s.begin():
        import_jobs(s, source_name=SRC, kind="synthetic", records=MAIN_JOBS, synthetic=True, now=NOW)
        import_jobs(s, source_name=SRC_BAD, kind="synthetic", records=BAD_JOBS, synthetic=True, now=NOW)
        for src in (SRC, SRC_BAD):
            index_jobs(s, HashingEmbedder(), src)
    yield
    _purge()


@pytest.fixture(autouse=True)
def wiring():
    limiter.reset()

    def db():
        with Session(engine, expire_on_commit=False) as s:
            yield s
    app.dependency_overrides[get_db] = db
    app.dependency_overrides[settings_dep] = lambda: Settings(job_source=SRC)
    app.dependency_overrides[services_dep] = lambda: FakeServices(CachedEmbedder(HashingEmbedder()))
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


def email():
    return f"{TAG}-{uuid.uuid4().hex[:8]}@example.com"


def signup(client, em=None, pw=PW):
    r = client.post("/api/v1/auth/register", json={"email": em or email(), "password": pw}, headers=H)
    assert r.status_code == 201, r.text
    return r.json()


def user_headers(client):
    """Bearer-authenticated headers for a brand-new user (no cookie jar involved)."""
    return {"Authorization": f"Bearer {signup(client)['token']}"}


PROFILE = {"graduation_year": 2029, "country": "in", "experience_years": 0, "skills": ["Python", "python", "SQL"],
           "interest_text": "AI assistants with python and retrieval", "preferred_locations": ["Bengaluru"],
           "work_style": "any", "projects": [{"title": "RAG bot", "description": "retrieval over docs"}]}


def with_profile(client, extra=None):
    h = user_headers(client)
    r = client.post("/api/v1/profiles", json={**PROFILE, **(extra or {})}, headers=h)
    assert r.status_code == 201, r.text
    return h


# ---------------- authentication ----------------
def test_register_sets_httponly_cookie_and_me_works(client):
    r = client.post("/api/v1/auth/register", json={"email": email(), "password": PW}, headers=H)
    assert r.status_code == 201
    sc = r.headers["set-cookie"].lower()
    assert "httponly" in sc and "samesite=lax" in sc and "ml_session=" in sc
    me = client.get("/api/v1/auth/me")
    assert me.status_code == 200 and me.json()["is_admin"] is False
    assert "password" not in me.text


def test_password_is_stored_as_argon2_never_plaintext(client):
    em = email()
    signup(client, em)
    with Session(engine) as s:
        h = s.execute(text("select password_hash from users where email=:e"), {"e": em}).scalar()
        raw = s.execute(text("select token_hash from user_sessions order by id desc limit 1")).scalar()
    assert h.startswith("$argon2id$") and PW not in h and len(raw) == 64


def test_duplicate_and_weak_registration(client):
    em = email()
    signup(client, em)
    assert client.post("/api/v1/auth/register", json={"email": em, "password": PW}, headers=H).status_code == 409
    r = client.post("/api/v1/auth/register", json={"email": email(), "password": "short"}, headers=H)
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
    assert "short" not in r.text and r.json()["error"]["request_id"]            # submitted values never echoed


def test_login_failure_is_indistinguishable_for_unknown_email_and_wrong_password(client):
    em = email()
    signup(client, em)
    a = client.post("/api/v1/auth/login", json={"email": em, "password": "wrong-password-1"}, headers=H)
    b = client.post("/api/v1/auth/login", json={"email": email(), "password": "wrong-password-1"}, headers=H)
    assert a.status_code == b.status_code == 401
    assert a.json()["error"]["code"] == b.json()["error"]["code"] == "invalid_credentials"
    assert a.json()["error"]["message"] == b.json()["error"]["message"]
    assert client.post("/api/v1/auth/login", json={"email": em.upper(), "password": PW}, headers=H).status_code == 200


def test_logout_revokes_the_session(client):
    token = signup(client)["token"]
    h = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/v1/auth/me", headers=h).status_code == 200
    assert TestClient(app).post("/api/v1/auth/logout", headers=h).status_code == 204
    assert client.get("/api/v1/auth/me", headers=h).status_code == 401


def test_expired_session_is_rejected(client):
    token = signup(client)["token"]
    with Session(engine) as s, s.begin():
        s.execute(update(UserSession).values(expires_at=NOW - timedelta(minutes=1))
                  .where(UserSession.token_hash == __import__("app.core.security", fromlist=["x"]).token_hash(token)))
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_csrf_header_required_for_cookie_auth_only(client):
    token = signup(client)["token"]                      # client now holds the session cookie
    assert client.post("/api/v1/profiles", json=PROFILE).status_code == 403          # cookie, no header
    assert client.post("/api/v1/profiles", json=PROFILE, headers=H).status_code == 201
    fresh = TestClient(app)
    assert fresh.patch("/api/v1/profiles/me", json={"summary": "x"},
                       headers={"Authorization": f"Bearer {token}"}).status_code == 200   # bearer: no CSRF header


def test_login_rate_limit(client):
    em = email()
    signup(client, em)
    limiter.reset()
    codes = [client.post("/api/v1/auth/login", json={"email": em, "password": "wrong-password-1"},
                         headers=H).status_code for _ in range(7)]
    assert codes[:5] == [401] * 5 and 429 in codes[5:]
    r = client.post("/api/v1/auth/login", json={"email": em, "password": PW}, headers=H)
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


@pytest.mark.parametrize("method,path", [
    ("GET", "/api/v1/auth/me"), ("POST", "/api/v1/auth/logout"), ("POST", "/api/v1/profiles"),
    ("GET", "/api/v1/profiles/me"), ("PATCH", "/api/v1/profiles/me"), ("GET", "/api/v1/profiles/preferences"),
    ("PATCH", "/api/v1/profiles/preferences"), ("POST", "/api/v1/profiles/preferences/undo"),
    ("GET", "/api/v1/profiles/preferences/history"), ("DELETE", "/api/v1/profiles/preferences"),
    ("GET", "/api/v1/jobs"), ("GET", "/api/v1/jobs/search?q=a"), ("GET", "/api/v1/jobs/1"),
    ("POST", "/api/v1/recommendations/generate"), ("GET", "/api/v1/recommendations"),
    ("GET", "/api/v1/recommendations/1"), ("GET", "/api/v1/recommendations/1/explanation"),
    ("GET", "/api/v1/recommendations/diagnostics"), ("GET", "/api/v1/evaluations/experiments"),
    ("GET", "/api/v1/account/export"), ("DELETE", "/api/v1/account"), ("POST", "/api/v1/jobs/import")])
def test_every_protected_endpoint_requires_authentication(client, method, path):
    r = client.request(method, path, json={} if method != "GET" else None)
    assert r.status_code == 401 and r.json()["error"]["code"] == "not_authenticated"


# ---------------- profile ----------------
def test_profile_lifecycle_and_versions(client):
    h = user_headers(client)
    assert client.get("/api/v1/profiles/me", headers=h).status_code == 404
    r = client.post("/api/v1/profiles", json=PROFILE, headers=h)
    assert r.status_code == 201
    p = r.json()
    assert p["skills"] == ["python", "sql"] and p["country"] == "IN" and p["version"] == 1   # normalised + deduped
    assert client.post("/api/v1/profiles", json=PROFILE, headers=h).status_code == 409
    r2 = client.patch("/api/v1/profiles/me", json={"graduation_year": 2030, "skills": ["Rust"]}, headers=h)
    assert r2.status_code == 200 and r2.json()["version"] == 2 and r2.json()["skills"] == ["rust"]
    assert r2.json()["projects"][0]["title"] == "RAG bot"                                 # untouched fields survive
    with Session(engine) as s:
        assert s.execute(text("select count(*) from profile_versions pv join candidate_profiles cp on "
                              "cp.id=pv.profile_id join users u on u.id=cp.user_id where u.email like :p"),
                         {"p": f"{TAG}%"}).scalar() >= 2


@pytest.mark.parametrize("bad", [{"graduation_year": 1800}, {"country": "India"}, {"experience_years": -1},
                                 {"skills": [""]}, {"work_style": "sometimes"}, {"unknown_field": 1},
                                 {"work_authorization": ["USA"]}, {"projects": [{"title": ""}]}])
def test_profile_validation(client, bad):
    h = user_headers(client)
    r = client.post("/api/v1/profiles", json=bad, headers=h)
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_empty_patch_rejected(client):
    h = with_profile(client)
    assert client.patch("/api/v1/profiles/me", json={}, headers=h).status_code == 422


# ---------------- preferences ----------------
def test_preference_statement_conflict_undo_history_purge(client):
    h = with_profile(client)
    r = client.patch("/api/v1/profiles/preferences", json={"statement": "I only want remote internships."}, headers=h)
    assert r.status_code == 200 and r.json()["applied"] and r.json()["change_set_id"]
    head = r.json()["head"]
    c = client.patch("/api/v1/profiles/preferences", json={"statement": "I only want hybrid roles."}, headers=h).json()
    assert c["conflicts"] and c["change_set_id"] is None and c["head"] == head          # nothing changed
    stale = client.patch("/api/v1/profiles/preferences",
                         json={"statement": "I want AI roles.", "expected_head": head - 1}, headers=h)
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "stale_head"
    junk = client.patch("/api/v1/profiles/preferences", json={"statement": "The weather is nice."}, headers=h).json()
    assert junk["unparsed"] and not junk["applied"]
    assert [p["value"] for p in client.get("/api/v1/profiles/preferences", headers=h).json()["items"]] == ["remote"]
    assert client.get("/api/v1/profiles/preferences/history", headers=h).json()["items"]
    assert client.post("/api/v1/profiles/preferences/undo", headers=h).status_code == 200
    assert client.get("/api/v1/profiles/preferences", headers=h).json()["items"] == []
    assert client.post("/api/v1/profiles/preferences/undo", headers=h).json()["error"]["code"] == "nothing_to_undo"
    client.patch("/api/v1/profiles/preferences", json={"statement": "I want AI roles."}, headers=h)
    assert client.delete("/api/v1/profiles/preferences", headers=h).status_code == 400            # needs confirm
    assert client.get("/api/v1/profiles/preferences?include_inactive=true", headers=h).json()["items"]
    assert client.delete("/api/v1/profiles/preferences?confirm=true", headers=h).json()["deleted"] >= 1
    assert client.get("/api/v1/profiles/preferences?include_inactive=true", headers=h).json()["items"] == []


def test_confirm_endpoint_rejects_malformed_intents(client):
    h = user_headers(client)
    r = client.post("/api/v1/profiles/preferences/confirm", json={"clause": "x", "intent": {"type": "Nope"}}, headers=h)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_intent"
    ok = client.post("/api/v1/profiles/preferences/confirm", headers=h, json={
        "clause": "no frontend", "intent": {"type": "SetPref", "kind": "exclude", "category": "role_family",
                                            "value": "frontend", "replace_cue": False, "expires_at": None}})
    assert ok.status_code == 200 and ok.json()["applied"]


# ---------------- jobs ----------------
def test_jobs_list_filters_pagination_and_validation(client):
    h = user_headers(client)
    r = client.get("/api/v1/jobs?page_size=5&sort=title&order=asc", headers=h).json()
    assert r["total"] == 31 and len(r["items"]) == 5 and r["page"] == 1
    titles = [i["title"] for i in r["items"]]
    assert titles == sorted(titles)
    assert client.get("/api/v1/jobs?remote_policy=remote", headers=h).json()["total"] == 1
    assert client.get("/api/v1/jobs?page_size=1000", headers=h).status_code == 422
    assert client.get("/api/v1/jobs?sort=password", headers=h).status_code == 422             # whitelist only
    assert client.get("/api/v1/jobs?source=nope", headers=h).status_code == 404


def test_job_detail_versions_and_search(client):
    h = user_headers(client)
    jid = client.get("/api/v1/jobs?company=apitestco1", headers=h).json()["items"][0]["id"]
    d = client.get(f"/api/v1/jobs/{jid}", headers=h).json()
    assert d["title"] == "AI Engineering Intern" and d["requirements"]["allowed_graduation_years"] == [2029]
    assert d["skills"][0]["name"] == "python" and "field_evidence" in d
    assert client.get(f"/api/v1/jobs/{jid}/versions", headers=h).json()["items"][0]["version"] == 1
    assert client.get("/api/v1/jobs/99999999", headers=h).status_code == 404
    for m in ("keyword", "semantic", "hybrid"):
        r = client.get("/api/v1/jobs/search?q=llm assistants retrieval&method=" + m, headers=h).json()
        assert r["method_used"] == m and r["results"] and r["degraded"] is None
        assert [x["rank"] for x in r["results"]] == list(range(1, len(r["results"]) + 1))
    assert client.get("/api/v1/jobs/search?q=", headers=h).status_code == 422


def test_search_degrades_to_keyword_when_embeddings_unavailable(client):
    app.dependency_overrides[services_dep] = lambda: FakeServices(None)
    h = user_headers(client)
    r = client.get("/api/v1/jobs/search?q=llm assistants&method=hybrid", headers=h).json()
    assert r["method_used"] == "keyword" and "semantic_unavailable" in r["degraded"] and r["results"]


def test_import_is_admin_only_idempotent_and_bounded(client):
    h = user_headers(client)
    body = {"source_name": f"{TAG}-imp", "records": [jb(900, "Imp Intern", "Open to students graduating in 2029.")]}
    assert client.post("/api/v1/jobs/import", json=body, headers=h).json()["error"]["code"] == "forbidden"
    em = email()
    tok = signup(client, em)["token"]
    with Session(engine) as s, s.begin():
        s.execute(update(User).values(is_admin=True).where(User.email == em))
    ah = {"Authorization": f"Bearer {tok}"}
    a = client.post("/api/v1/jobs/import", json=body, headers=ah)
    b = client.post("/api/v1/jobs/import", json=body, headers=ah)
    assert a.status_code == 201 and a.json()["created"] == 1 and b.json()["unchanged"] == 1 and b.json()["created"] == 0
    bad = client.post("/api/v1/jobs/import", headers=ah,
                      json={"source_name": f"{TAG}-imp", "records": [{"company": "x"}]})
    assert bad.json()["rejected"] == 1 and bad.json()["errors"]
    big = {"source_name": f"{TAG}-imp", "records": [{"company": "c"}] * 501}
    assert client.post("/api/v1/jobs/import", json=big, headers=ah).status_code == 413


# ---------------- recommendations ----------------
def test_generate_requires_profile_and_query(client):
    h = user_headers(client)
    r0 = client.post("/api/v1/recommendations/generate", json={}, headers=h)
    assert r0.json()["error"]["code"] == "profile_required"
    client.post("/api/v1/profiles", json={"graduation_year": 2029}, headers=h)
    r = client.post("/api/v1/recommendations/generate", json={}, headers=h)
    assert r.status_code == 422 and r.json()["error"]["code"] == "query_required"


def test_generate_recommendations_end_to_end(client):
    h = with_profile(client)
    r = client.post("/api/v1/recommendations/generate", json={"top_n": 10}, headers=h)
    assert r.status_code == 201, r.text
    out = r.json()
    ids = {i["job"]["external_id"] for i in out["recommended"]}
    assert {"j1", "j3", "j4"} <= ids                                   # eligible AI roles (any work style)
    assert "j5" not in ids                                             # accepts only 2027 graduates
    assert all(i["eligibility"]["status"] == "ELIGIBLE" for i in out["recommended"])
    ex = {e["job_id"] for e in out["excluded_ineligible"]}
    assert any(e["blocking_rules"][0]["rule"] == "graduation_year" for e in out["excluded_ineligible"]) and ex
    top = out["recommended"][0]
    assert set(top["contributions"]) == {"technical", "project", "interest", "work_preference", "location", "freshness"}
    assert abs(sum(top["contributions"].values()) - top["score"]) < 1e-9
    assert out["funnel"]["corpus_active"] >= 31 and "scope_note" in out["funnel"]
    # persisted + retrievable + diagnostics
    assert client.get("/api/v1/recommendations", headers=h).json()["run_id"] == out["run_id"]
    rid = top["recommendation_id"]
    det = client.get(f"/api/v1/recommendations/{rid}", headers=h).json()
    assert det["job"]["external_id"] == top["job"]["external_id"] and det["eligibility"]["rules"] is not None
    dg = client.get("/api/v1/recommendations/diagnostics", headers=h).json()
    assert dg["zero_match_category"] == "NOT_ZERO" and dg["is_system_problem"] is False


def test_recommendations_are_private_to_their_owner(client):
    ha = with_profile(client)
    hb = with_profile(client)
    ra = client.post("/api/v1/recommendations/generate", json={}, headers=ha).json()
    rid = ra["recommended"][0]["recommendation_id"]
    for path in (f"/api/v1/recommendations/{rid}", f"/api/v1/recommendations/{rid}/explanation",
                 f"/api/v1/recommendations/{rid}/evidence", f"/api/v1/recommendations?run_id={ra['run_id']}"):
        r = client.get(path, headers=hb)
        assert r.status_code == 404, path                                   # same answer as "does not exist"
    assert client.post("/api/v1/recommendations/compare", json={"recommendation_ids": [rid, rid + 1]},
                       headers=hb).status_code == 404
    assert client.get(f"/api/v1/recommendations/{rid}", headers=ha).status_code == 200


def test_remote_only_user_gets_verification_queue(client):
    h = with_profile(client, {"remote_only": True})
    out = client.post("/api/v1/recommendations/generate", json={}, headers=h).json()
    q = {i["job"]["external_id"] for i in out["verification_queue"]}
    assert "j6" in q                                                     # remote only 'as an exception'
    assert "j6" not in {i["job"]["external_id"] for i in out["recommended"]}


def test_zero_match_is_explained_not_empty(client):
    h = with_profile(client)
    out = client.post("/api/v1/recommendations/generate", json={"source": SRC_BAD}, headers=h).json()
    assert out["recommended"] == [] and out["zero_match_category"] == "NO_ELIGIBLE_JOBS"
    assert "eligibility" in out["why_empty"] and out["excluded_ineligible"]
    dg = client.get("/api/v1/recommendations/diagnostics", headers=h).json()
    assert dg["is_system_problem"] is False and dg["funnel"]["ineligible"] == dg["funnel"]["retrieved"]


def test_saved_preferences_change_recommendations_via_api(client):
    h = with_profile(client)
    base = client.post("/api/v1/recommendations/generate", json={}, headers=h).json()
    assert "j3" in {i["job"]["external_id"] for i in base["recommended"]}      # on-site AI job present
    client.patch("/api/v1/profiles/preferences", json={"statement": "I only want remote internships."}, headers=h)
    out = client.post("/api/v1/recommendations/generate", json={}, headers=h).json()
    ids = {i["job"]["external_id"] for i in out["recommended"]}
    assert "j3" not in ids and "j4" in ids and out["funnel"]["preference_excluded"] >= 1
    client.patch("/api/v1/profiles/preferences", json={"statement": "Actually, Bengaluru is fine for AI roles."},
                 headers=h)
    out2 = client.post("/api/v1/recommendations/generate", json={}, headers=h).json()
    assert "j3" in {i["job"]["external_id"] for i in out2["recommended"]}      # exception re-admits it
    off = client.post("/api/v1/recommendations/generate", json={"use_memory": False}, headers=h).json()
    assert off["funnel"]["preference_excluded"] == 0


def test_degraded_mode_without_embeddings_still_recommends(client):
    app.dependency_overrides[services_dep] = lambda: FakeServices(None)
    h = with_profile(client)
    out = client.post("/api/v1/recommendations/generate", json={}, headers=h).json()
    assert out["degraded"] == ["semantic_unavailable"] and out["recommended"]
    assert all(i["features"]["interest"] is None for i in out["recommended"])           # unknown, not faked
    assert all(i["eligibility"]["status"] == "ELIGIBLE" for i in out["recommended"])
    assert client.get("/api/v1/recommendations/diagnostics", headers=h).json()["degraded"] == ["semantic_unavailable"]


def test_explanation_evidence_and_compare(client):
    h = with_profile(client)
    out = client.post("/api/v1/recommendations/generate", json={}, headers=h).json()
    ids = [i["recommendation_id"] for i in out["recommended"][:2]]
    e = client.get(f"/api/v1/recommendations/{ids[0]}/explanation", headers=h).json()
    assert e["method"] == "template" and e["fallback_reason"] == "llm_disabled" and e["rejected_claims"] == 0
    assert "requirements" in e["sections"] and "not hiring probabilities" in e["disclaimer"]
    ev = client.get(f"/api/v1/recommendations/{ids[0]}/evidence", headers=h).json()
    jid = out["recommended"][0]["job"]["id"]
    text_ = client.get(f"/api/v1/jobs/{jid}", headers=h).json()["description"]
    quoted = [i["job_evidence"] for i in ev["items"] if i["job_evidence"] and i["job_evidence"]["start"] >= 0]
    assert quoted and all(q["excerpt"] in (out["recommended"][0]["job"]["title"] + "\n" + text_) for q in quoted)
    cmp_ = client.post("/api/v1/recommendations/compare", json={"recommendation_ids": ids}, headers=h)
    assert cmp_.status_code == 200 and len(cmp_.json()["columns"]) == 2
    assert client.post("/api/v1/recommendations/compare", json={"recommendation_ids": [ids[0]]},
                       headers=h).status_code == 422
    assert client.post("/api/v1/recommendations/compare", json={"recommendation_ids": [ids[0]] * 2},
                       headers=h).status_code == 422                       # duplicates collapse to <2 distinct


# ---------------- evaluations ----------------
def test_evaluation_endpoints_read_only_with_compare_and_404(client):
    h = user_headers(client)
    with Session(engine) as s, s.begin():
        a = Experiment(config={"method": "x", "dataset": "d", "k": 1}, environment={},
                       metrics={"all": {"p5": 0.5, "n": 4}, "only_a": 1})
        b = Experiment(config={"method": "y", "dataset": "d", "k": 2}, environment={},
                       metrics={"all": {"p5": 0.75, "n": 4}})
        s.add_all([a, b])
        s.flush()
        ia, ib = a.id, b.id
    try:
        lst = client.get("/api/v1/evaluations/experiments?limit=200", headers=h).json()["items"]
        assert {ia, ib} <= {x["id"] for x in lst}
        assert client.get(f"/api/v1/evaluations/experiments/{ia}", headers=h).json()["metrics"]["all"]["p5"] == 0.5
        c = client.get(f"/api/v1/evaluations/compare?ids={ia},{ib}", headers=h).json()
        assert c["delta_vs_first"]["all.p5"][str(ib)] == pytest.approx(0.25)
        assert "only_a" not in c["metrics"]                                   # only metrics both experiments have
        assert set(c["config_differences"]) == {"method", "k"}
        assert client.get(f"/api/v1/evaluations/compare?ids={ia},99999999", headers=h).status_code == 404
        assert client.get("/api/v1/evaluations/compare?ids=1;DROP", headers=h).status_code == 422
        assert client.get("/api/v1/evaluations/experiments/99999999", headers=h).status_code == 404
    finally:
        with Session(engine) as s, s.begin():
            s.query(Experiment).filter(Experiment.id.in_([ia, ib])).delete()


# ---------------- account ----------------
def test_export_and_delete_account(client):
    em = email()
    tok = signup(client, em)["token"]
    h = {"Authorization": f"Bearer {tok}"}
    client.post("/api/v1/profiles", json=PROFILE, headers=h)
    client.patch("/api/v1/profiles/preferences", json={"statement": "I want AI roles."}, headers=h)
    client.post("/api/v1/recommendations/generate", json={}, headers=h)
    ex = client.get("/api/v1/account/export", headers=h).json()
    assert ex["account"]["email"] == em and ex["profile"]["skills"] == ["python", "sql"]
    assert ex["preferences"] and ex["recommendation_runs"] and "password" not in str(ex).lower()
    assert client.request("DELETE", "/api/v1/account", json={"password": "wrong-password-1", "confirm": "DELETE"},
                          headers=h).status_code == 403
    assert client.request("DELETE", "/api/v1/account", json={"password": PW, "confirm": "yes"},
                          headers=h).status_code == 422
    assert client.request("DELETE", "/api/v1/account", json={"password": PW, "confirm": "DELETE"},
                          headers=h).status_code == 204
    assert client.get("/api/v1/auth/me", headers=h).status_code == 401
    assert client.post("/api/v1/auth/login", json={"email": em, "password": PW}, headers=H).status_code == 401
    with Session(engine) as s:
        assert s.execute(text("select count(*) from users where email=:e"), {"e": em}).scalar() == 0
        assert s.execute(text("select count(*) from candidate_profiles where user_id not in (select id from users)")
                         ).scalar() == 0


# ---------------- platform behaviour ----------------
def test_error_envelope_security_headers_and_request_id(client):
    r = client.get("/api/v1/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found" and r.json()["error"]["request_id"]
    assert client.post("/api/v1/health").json()["error"]["code"] == "method_not_allowed"
    h = client.get("/api/v1/health", headers={"X-Request-ID": "abc-12345678"})
    assert h.headers["x-request-id"] == "abc-12345678" and h.headers["x-content-type-options"] == "nosniff"
    assert h.headers["x-frame-options"] == "DENY" and h.headers["cache-control"] == "no-store"
    evil = client.get("/api/v1/health", headers={"X-Request-ID": "x\r\ninjected"})
    assert "injected" not in evil.headers["x-request-id"]                           # unsafe ids are replaced


def test_oversized_body_rejected(client):
    r = client.post("/api/v1/auth/login", content=b"x" * 1_100_000, headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["error"]["code"] == "payload_too_large"


def test_cors_allows_only_configured_origin(client):
    ok = client.options("/api/v1/health", headers={"Origin": "http://localhost:3000",
                                                   "Access-Control-Request-Method": "GET"})
    bad = client.options("/api/v1/health", headers={"Origin": "https://evil.example",
                                                    "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "access-control-allow-origin" not in bad.headers


def test_ready_reports_database_and_degradation(client):
    app.dependency_overrides[services_dep] = lambda: FakeServices(None)
    r = client.get("/api/v1/ready")
    assert r.status_code == 200 and r.json()["checks"]["database"] == "ok" and r.json()["checks"]["llm"] == "disabled"

    def dead_db():
        bad = create_engine("postgresql+psycopg2://x:y@127.0.0.1:1/none", connect_args={"connect_timeout": 1})
        with Session(bad) as s:
            yield s
    app.dependency_overrides[get_db] = dead_db
    r2 = client.get("/api/v1/ready")
    assert r2.status_code == 503 and r2.json()["status"] == "unavailable" and "password" not in r2.text.lower()
