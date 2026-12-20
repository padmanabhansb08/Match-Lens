import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.orm import Session

from app.ingestion.importer import expire_jobs, import_jobs, parse_csv, parse_json
from app.models.tables import IngestionRun, Job, JobSkill, JobVersion

URL = "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens_test"
try:
    engine = create_engine(URL)
    with engine.connect() as c:
        ok = c.execute(text("select to_regclass('public.jobs')")).scalar() is not None
except Exception:  # noqa: BLE001
    ok = False
pytestmark = pytest.mark.skipif(not ok, reason="Postgres not available/migrated")
NOW = datetime(2026, 12, 20, tzinfo=UTC)
FIXTURE = Path(__file__).resolve().parents[2] / "data" / "fixtures" / "synthetic_jobs.json"


@pytest.fixture
def s():
    conn = engine.connect()
    tx = conn.begin()
    sess = Session(bind=conn, join_transaction_mode="create_savepoint")
    yield sess
    sess.close()
    tx.rollback()
    conn.close()


def rec(**kw):
    d = {"external_id": "a1", "company": "Acme Inc", "title": "Backend Intern",
         "description": "Build APIs.\nGraduating batches 2026 to 2027 only.\nRequirements:\nPython",
         "location": "Bangalore", "source_url": "https://acme.example/j/1"}
    d.update(kw)
    return d


def run(s, records, **kw):
    return import_jobs(s, source_name="t", kind="json", records=records, now=NOW, **kw)


def test_reimport_is_idempotent(s):
    r1 = run(s, [rec()])
    r2 = run(s, [rec()])
    assert (r1.created, r2.created, r2.unchanged) == (1, 0, 1)
    assert s.scalar(select(func.count()).select_from(Job)) == 1
    assert s.scalar(select(func.count()).select_from(JobVersion)) == 1


def test_change_creates_auditable_version(s):
    run(s, [rec()])
    st = run(s, [rec(description="Build APIs.\nGraduating batches 2028 to 2029 only.\n"
                                 "Requirements:\nPython")])
    assert st.updated == 1
    versions = s.scalars(select(JobVersion).order_by(JobVersion.version)).all()
    assert [v.version for v in versions] == [1, 2]
    assert versions[1].change_summary["allowed_graduation_years"] == [[2026, 2027], [2028, 2029]]


def test_missing_eligibility_stays_null(s):
    run(s, [rec(description="Build APIs.")])
    job = s.scalars(select(Job)).one()
    assert job.allowed_graduation_years is None and job.eligible_countries is None
    assert job.min_experience_years is None and "allowed_graduation_years" not in job.field_evidence


def test_evidence_and_skills_persisted(s):
    run(s, [rec()])
    job = s.scalars(select(Job)).one()
    ev = job.field_evidence["allowed_graduation_years"]
    assert ev["evidence"].startswith("Graduating batches") and ev["method"] == "rule"
    assert s.scalar(select(func.count()).select_from(JobSkill).where(JobSkill.job_id == job.id)) == 1


def test_malformed_records_isolated(s):
    st = run(s, [rec(), {"company": "X"}, rec(external_id="a2", title="  "), rec(external_id="a3")])
    assert (st.created, st.rejected) == (2, 2) and len(st.errors) == 2
    run_row = s.scalars(select(IngestionRun)).one()
    assert run_row.rejected == 2 and run_row.status == "completed_with_errors"


def test_expired_on_import_and_expiry_job(s):
    run(s, [rec(external_id="e1", expires_at="2026-01-01T00:00:00+00:00"),
            rec(external_id="e2", expires_at="2027-01-01T00:00:00+00:00")])
    active = s.scalars(select(Job.external_id).where(Job.is_active.is_(True))).all()
    assert active == ["e2"]
    assert expire_jobs(s, now=datetime(2027, 6, 1, tzinfo=UTC)) == 1
    assert s.scalars(select(Job.is_active)).all() == [False, False]


def test_exact_duplicate_linked_not_deleted(s):
    run(s, [rec(external_id="d1", source_url="https://acme.example/j/1"),
            rec(external_id="d2", source_url="https://acme.example/j/1?utm_source=x")])
    jobs = s.scalars(select(Job).order_by(Job.id)).all()
    assert len(jobs) == 2 and jobs[1].duplicate_of_id == jobs[0].id


def test_uncertain_duplicate_reported_not_merged(s):
    run(s, [rec(external_id="u1")])
    st = run(s, [rec(external_id="u2", source_url="https://other.example/2",
                     description="A totally different body of text.")])
    assert len(st.duplicate_candidates) == 1
    assert s.scalars(select(Job).where(Job.external_id == "u2")).one().duplicate_of_id is None


def test_csv_and_json_parsing():
    assert parse_csv("external_id,company,title,description\n1,A,B,C\n")[0]["title"] == "B"
    assert parse_json(json.dumps({"jobs": [{"a": 1}]})) == [{"a": 1}]
    with pytest.raises(ValueError):
        parse_json('"nope"')


def test_synthetic_dataset_import_and_reimport(s):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))["jobs"]
    assert len(data) >= 100
    st = import_jobs(s, source_name="synthetic-dev", kind="synthetic", records=data,
                     synthetic=True, now=NOW)
    assert st.rejected == 0 and st.created == len(data)
    by_id = {j.external_id: j for j in s.scalars(select(Job)).all()}
    assert by_id["syn-0906"].is_active is False                     # expired
    assert by_id["syn-0907"].fixed_compensation is None              # "up to" is not fixed pay
    assert by_id["syn-0900"].allowed_graduation_years == [2027]
    assert by_id["syn-0905"].field_evidence["remote_policy"]["confidence"] < 0.6
    assert by_id["syn-0909"].duplicate_of_id == by_id["syn-0901"].id
    assert by_id["syn-0910"].duplicate_of_id == by_id["syn-0901"].id
    assert by_id["syn-0903"].allowed_graduation_years is None       # missing stays unknown
    again = import_jobs(s, source_name="synthetic-dev", kind="synthetic", records=data,
                        synthetic=True, now=NOW)
    assert again.created == 0 and again.updated == 0 and again.unchanged == len(data)
