"""Shared harness for the HTTP tests: real test database, TEST-ONLY hashing embedder, LLM disabled."""
import uuid
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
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
from app.models.tables import Company, Job, JobSource, User

URL = "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens_test"
try:
    engine = create_engine(URL, pool_size=5)
    with engine.connect() as c:
        ok = c.execute(text("select 1 from information_schema.tables where table_name='user_sessions'")).scalar()
except Exception:  # noqa: BLE001
    ok = None
HAVE_DB = bool(ok)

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


@pytest.fixture(scope="module")
def corpus():
    _purge()
    with Session(engine) as s, s.begin():
        import_jobs(s, source_name=SRC, kind="synthetic", records=MAIN_JOBS, synthetic=True, now=NOW)
        import_jobs(s, source_name=SRC_BAD, kind="synthetic", records=BAD_JOBS, synthetic=True, now=NOW)
        for src in (SRC, SRC_BAD):
            index_jobs(s, HashingEmbedder(), src)
    yield
    _purge()


@pytest.fixture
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


