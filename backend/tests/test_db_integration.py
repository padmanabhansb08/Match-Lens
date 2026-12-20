"""Needs the compose Postgres with migrations applied; skipped otherwise."""
import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.tables import (
    Company,
    EvaluationDataset,
    EvaluationLabel,
    Job,
    JobEmbedding,
    JobSource,
)

URL = os.environ.get("MATCHLENS_SYNC_DATABASE_URL",
                     "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens_test")
try:
    engine = create_engine(URL)
    with engine.connect() as c:
        c.execute(text("select 1"))
        migrated = c.execute(text("select to_regclass('public.jobs')")).scalar() is not None
except Exception:  # noqa: BLE001
    migrated = False
pytestmark = pytest.mark.skipif(not migrated, reason="Postgres not available/migrated")


@pytest.fixture
def session():
    conn = engine.connect()
    tx = conn.begin()
    s = Session(bind=conn)
    yield s
    s.close()
    tx.rollback()  # every test leaves the DB untouched
    conn.close()


def make_job(s, title, desc, ext="1"):
    src = s.query(JobSource).filter_by(name="t").first() or JobSource(
        name="t", kind="synthetic", is_synthetic=True)
    co = s.query(Company).filter_by(normalized_name="acme").first() or Company(
        name="Acme", normalized_name="acme")
    s.add_all([src, co])
    s.flush()
    j = Job(source_id=src.id, external_id=ext, company_id=co.id, title=title,
            original_description=desc, cleaned_description=desc, content_hash="h" + ext)
    s.add(j)
    s.flush()
    return j


def test_full_text_search_weights_title(session):
    a = make_job(session, "Backend Intern", "python services", "1")
    b = make_job(session, "Designer", "we use backend tooling", "2")
    rows = session.execute(text(
        "select id from jobs where search_vector @@ plainto_tsquery('english','backend') "
        "order by ts_rank(search_vector, plainto_tsquery('english','backend')) desc"
    )).scalars().all()
    assert rows == [a.id, b.id]  # title match (weight A) outranks description match (B)


def test_pgvector_cosine_order(session):
    j1 = make_job(session, "A", "x", "1")
    j2 = make_job(session, "B", "y", "2")
    for j, v in ((j1, 0), (j2, 1)):
        vec = [0.0] * 384
        vec[v] = 1.0
        session.add(JobEmbedding(job_id=j.id, section="full", model_name="m",
                                 model_version="1", embedding=vec, content_hash="h"))
    session.flush()
    q = "[" + ",".join(["1"] + ["0"] * 383) + "]"
    ids = session.execute(text(
        "select job_id from job_embeddings order by embedding <=> cast(:q as vector)"),
        {"q": q}).scalars().all()
    assert ids == [j1.id, j2.id]


def test_wrong_embedding_dimension_rejected(session):
    j = make_job(session, "A", "x")
    session.add(JobEmbedding(job_id=j.id, section="full", model_name="m",
                             model_version="1", embedding=[0.1] * 10))
    with pytest.raises(Exception):  # noqa: B017  (driver-specific DataError)
        session.flush()


def test_reimport_same_external_id_rejected(session):
    make_job(session, "A", "x", "1")
    with pytest.raises(IntegrityError):
        make_job(session, "A2", "x2", "1")


def test_relevance_check_constraint(session):
    j = make_job(session, "A", "x")
    ds = EvaluationDataset(name="d", version="1", split="dev")
    session.add(ds)
    session.flush()
    session.add(EvaluationLabel(dataset_id=ds.id, profile_key="p", job_id=j.id, relevance=5,
                                label_source="human"))
    with pytest.raises(IntegrityError):
        session.flush()


def test_invalid_remote_policy_rejected(session):
    j = make_job(session, "A", "x")
    j.remote_policy = "sometimes"
    with pytest.raises(IntegrityError):
        session.flush()
