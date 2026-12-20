"""Real importer output -> JobDoc -> template explanation -> independent validation (test DB)."""
from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session

from app.eligibility.engine import Candidate, JobRequirements, evaluate
from app.explanations import adapters
from app.explanations.schemas import ProfileFacts, ScoreInfo
from app.explanations.service import explain
from app.ingestion.importer import import_jobs
from app.models.tables import Job

URL = "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens_test"
try:
    engine = create_engine(URL)
    with engine.connect() as c:
        ok = c.execute(text("select to_regclass('public.jobs')")).scalar() is not None
except Exception:  # noqa: BLE001
    ok = False
pytestmark = pytest.mark.skipif(not ok, reason="test DB not available")


def test_importer_output_yields_fully_supported_explanation_and_edits_invalidate_it():
    conn = engine.connect()
    tx = conn.begin()
    s = Session(bind=conn, join_transaction_mode="create_savepoint")
    try:
        rec = {"external_id": "e1", "company": "Acme", "title": "AI Intern", "location": "Bengaluru, India",
               "published_at": "2026-12-01T00:00:00+00:00",
               "description": "<p>Build assistants.</p>\nGraduating batches 2028 to 2029 only.\n"
                              "This is a hybrid role.\n\nRequirements:\nPython\nDocker\nNice to have: Kubernetes"}
        import_jobs(s, source_name="t", kind="json", records=[rec], now=datetime(2026, 12, 20, tzinfo=UTC))
        job = s.scalars(select(Job)).one()
        doc = adapters.job_to_doc(s, job)
        prof = ProfileFacts(graduation_year=2029, country="IN", skills={"python"}, work_style="hybrid")
        d = evaluate(Candidate(graduation_year=2029, country="IN", skills={"python"}),
                     JobRequirements(allowed_graduation_years=job.allowed_graduation_years,
                                     remote_policy=job.remote_policy,
                                     evidence={k: v["evidence"] for k, v in job.field_evidence.items()}))
        e = explain(doc, prof, ScoreInfo(0.6, 1.0, {"work_preference": 1.0}, {}), d, "e1")
        assert e.rejected == [] and {c.section for c in e.claims} >= {"strengths", "missing", "requirements"}
        assert "<p>" not in doc.text                                   # quotes come from cleaned text
        # the job changes -> the OLD explanation must no longer validate against the NEW document
        import_jobs(s, source_name="t", kind="json", now=datetime(2026, 12, 21, tzinfo=UTC),
                    records=[{**rec, "description": "Build assistants.\nGraduating batches 2030 to 2031 only.\n"
                                                    "Requirements:\nPython"}])
        s.expire_all()
        new_doc = adapters.job_to_doc(s, s.scalars(select(Job)).one())
        assert new_doc.doc_id != doc.doc_id
        from app.explanations.validator import validate
        stale = validate(e, new_doc, prof)
        assert stale.rejected and not any(c.job_evidence for c in stale.claims)   # every cited claim fails
        assert all("different source document" in c.note for c in stale.rejected)
    finally:
        s.close()
        tx.rollback()
        conn.close()
