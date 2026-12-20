"""Idempotent job import.

Match order for an incoming record: (source, external_id) -> canonical URL -> content hash.
* unchanged  -> nothing written
* changed    -> job updated + new JobVersion with a field-level change summary
* new        -> job + version 1; exact duplicates of another job are linked via duplicate_of_id
* uncertain duplicates (same company/title/location, different text) are only *reported*
* malformed records are isolated (savepoint) and reported; they never abort the run
"""
import csv
import io
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime

from pydantic import BaseModel, ValidationError, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.extraction import rules
from app.ingestion import normalize as nz
from app.models.tables import (
    Company,
    IngestionRun,
    Job,
    JobSkill,
    JobSource,
    JobVersion,
    Skill,
)

TRACKED = ("allowed_graduation_years", "remote_policy", "min_experience_years",
           "eligible_countries", "fixed_compensation", "duration_months", "is_active", "title")


class RawJob(BaseModel):
    external_id: str | None = None
    company: str
    title: str
    description: str
    source_url: str | None = None
    application_url: str | None = None
    location: str | None = None
    company_domain: str | None = None
    published_at: datetime | None = None
    expires_at: datetime | None = None

    @field_validator("company", "title", "description")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("must not be blank")
        return v

    @field_validator("published_at", "expires_at", mode="before")
    @classmethod
    def _blank_to_none(cls, v: object) -> object:
        return None if v in ("", None) else v


@dataclass
class ImportStats:
    created: int = 0
    updated: int = 0
    unchanged: int = 0
    rejected: int = 0
    duplicates_linked: int = 0
    duplicate_candidates: list[dict] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)


def parse_csv(data: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data)))


def parse_json(data: str) -> list[dict]:
    obj = json.loads(data)
    if isinstance(obj, dict):
        obj = obj.get("jobs", [])
    if not isinstance(obj, list):
        raise ValueError("JSON must be a list of jobs or {'jobs': [...]}")
    return obj


def _extract(title: str, text: str) -> dict:
    ext = {
        "allowed_graduation_years": rules.grad_years(text),
        "remote_policy": rules.remote_policy(text),
        "min_experience_years": rules.min_experience(text),
        "eligible_countries": rules.eligible_countries(text),
        "duration_months": rules.duration_months(text),
        "required_degrees": rules.degrees(text),
        "fixed_compensation": rules.fixed_compensation(text),
        "employment_type": rules.employment_type(text, title),
    }
    return {k: v for k, v in ext.items() if v is not None}


def _get_or_create(session: Session, model, defaults: dict | None = None,  # type: ignore[no-untyped-def]
                   **kw):
    obj = session.scalars(select(model).filter_by(**kw)).first()
    if obj is None:
        obj = model(**kw, **(defaults or {}))
        session.add(obj)
        session.flush()
    return obj


def _fields_from(ext: dict) -> dict:
    out: dict = {}
    for k, f in ext.items():
        if k == "fixed_compensation":
            out["fixed_compensation"] = f.value["amount"]
            out["compensation_period"] = f.value["period"]
            out["currency"] = f.value["currency"]
        else:
            out[k] = f.value
    return out


def _evidence(ext: dict) -> dict:
    return {k: {"value": json.loads(json.dumps(f.value, default=str)), "evidence": f.evidence,
                "confidence": f.confidence, "method": f.method, "verified": f.verified}
            for k, f in ext.items()}


def _snapshot(job: Job) -> dict:
    return {k: json.loads(json.dumps(getattr(job, k), default=str)) for k in TRACKED} | {
        "content_hash": job.content_hash}


def _set_skills(session: Session, job: Job, req: dict[str, str], pref: dict[str, str]) -> None:
    session.query(JobSkill).filter_by(job_id=job.id).delete()
    for required, group in ((True, req), (False, pref)):
        for name, ev in group.items():
            sk = _get_or_create(session, Skill, name=name)
            session.add(JobSkill(job_id=job.id, skill_id=sk.id, required=required, evidence=ev))


def _import_one(session: Session, source: JobSource, raw: RawJob, stats: ImportStats,
                now: datetime) -> None:
    cleaned = nz.clean_text(raw.description)
    location, country = nz.normalize_location(raw.location)
    chash = nz.content_hash(raw.company, raw.title, location, cleaned)
    curl = nz.canonical_url(raw.source_url or raw.application_url)
    ext = _extract(raw.title, cleaned)
    vals = _fields_from(ext)
    req_sk, pref_sk = rules.skills(cleaned)

    existing: Job | None = None
    if raw.external_id:
        existing = session.scalars(select(Job).filter_by(
            source_id=source.id, external_id=raw.external_id)).first()
    # A record with an external_id is identified by it alone: two ids with identical text are
    # two listings (linked as duplicates), not one. URL/hash identity is a fallback for id-less rows.
    if existing is None and not raw.external_id and curl:
        existing = session.scalars(select(Job).filter_by(
            source_id=source.id, canonical_url=curl)).first()
    if existing is None and not raw.external_id:
        existing = session.scalars(select(Job).filter_by(
            source_id=source.id, content_hash=chash)).first()

    expired = raw.expires_at is not None and raw.expires_at <= now
    if existing is not None:
        if existing.content_hash == chash and existing.is_active == (not expired):
            existing.last_verified_at = now
            stats.unchanged += 1
            return
        before = _snapshot(existing)
        for k in ("allowed_graduation_years", "remote_policy", "min_experience_years",
                  "eligible_countries", "duration_months", "required_degrees", "fixed_compensation",
                  "compensation_period", "currency", "employment_type"):
            setattr(existing, k, vals.get(k))
        existing.title, existing.original_description = raw.title, raw.description
        existing.cleaned_description, existing.content_hash = cleaned, chash
        existing.location, existing.country = location, country
        existing.expires_at, existing.is_active = raw.expires_at, not expired
        existing.field_evidence, existing.last_verified_at = _evidence(ext), now
        session.flush()
        _set_skills(session, existing, req_sk, pref_sk)
        after = _snapshot(existing)
        diff = {k: [before[k], after[k]] for k in after if before.get(k) != after[k]
                and k != "content_hash"}
        n = session.query(JobVersion).filter_by(job_id=existing.id).count() + 1
        session.add(JobVersion(job_id=existing.id, version=n, content_hash=chash, snapshot=after,
                               change_summary=diff))
        stats.updated += 1
        return

    company = _get_or_create(session, Company, {"name": raw.company},
                             normalized_name=nz.normalize_company(raw.company))
    if raw.company_domain and not company.official_domain:
        company.official_domain = raw.company_domain.lower()

    dup = session.scalars(select(Job).where(
        Job.is_active.is_(True), Job.duplicate_of_id.is_(None),
        (Job.content_hash == chash) | ((Job.canonical_url == curl) if curl else False)
    )).first()
    job = Job(source_id=source.id, external_id=raw.external_id, company_id=company.id,
              title=raw.title, original_description=raw.description, cleaned_description=cleaned,
              source_url=raw.source_url, application_url=raw.application_url, canonical_url=curl,
              location=location, country=country, published_at=raw.published_at,
              expires_at=raw.expires_at, last_verified_at=now, content_hash=chash,
              is_active=not expired, field_evidence=_evidence(ext),
              extraction_confidence=(sum(f.confidence for f in ext.values()) / len(ext)
                                     if ext else None),
              duplicate_of_id=dup.id if dup else None, **vals)
    session.add(job)
    session.flush()
    _set_skills(session, job, req_sk, pref_sk)
    session.add(JobVersion(job_id=job.id, version=1, content_hash=chash, snapshot=_snapshot(job),
                           change_summary=None))
    stats.created += 1
    if dup:
        stats.duplicates_linked += 1
    else:  # uncertain duplicates: same company+title+location, different text -> report only
        similar = session.scalars(select(Job).where(
            Job.company_id == company.id, Job.title == raw.title, Job.location == location,
            Job.id != job.id, Job.is_active.is_(True))).first()
        if similar:
            stats.duplicate_candidates.append({"job_id": job.id, "candidate_of": similar.id})


def import_jobs(session: Session, *, source_name: str, kind: str, records: list[dict],
                synthetic: bool = False, now: datetime | None = None) -> ImportStats:
    now = now or datetime.now(UTC)
    source = _get_or_create(session, JobSource, {"kind": kind}, name=source_name)
    source.kind, source.is_synthetic = kind, synthetic
    run = IngestionRun(source_id=source.id)
    session.add(run)
    session.flush()
    stats = ImportStats()
    for i, rec in enumerate(records):
        try:
            raw = RawJob.model_validate(rec)
        except ValidationError as e:
            stats.rejected += 1
            stats.errors.append({"index": i, "external_id": rec.get("external_id")
                                 if isinstance(rec, dict) else None,
                                 "error": "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}"
                                                    for x in e.errors())})
            continue
        try:
            with session.begin_nested():  # a failing record rolls back only itself
                _import_one(session, source, raw, stats, now)
        except Exception as e:  # noqa: BLE001  isolate + report, never abort the run
            stats.rejected += 1
            stats.errors.append({"index": i, "external_id": raw.external_id,
                                 "error": f"{type(e).__name__}: {e}"[:300]})
    run.status = "completed" if not stats.errors else "completed_with_errors"
    run.finished_at = datetime.now(UTC)
    run.created, run.updated, run.unchanged, run.rejected = (
        stats.created, stats.updated, stats.unchanged, stats.rejected)
    run.errors = stats.errors or None
    session.flush()
    return stats


def expire_jobs(session: Session, now: datetime | None = None) -> int:
    """Deactivate jobs past expires_at and record an auditable version."""
    now = now or datetime.now(UTC)
    jobs = session.scalars(select(Job).where(Job.is_active.is_(True), Job.expires_at <= now)).all()
    for job in jobs:
        job.is_active = False
        n = session.query(JobVersion).filter_by(job_id=job.id).count() + 1
        session.add(JobVersion(job_id=job.id, version=n, content_hash=job.content_hash,
                               snapshot=_snapshot(job), change_summary={"is_active": [True, False]}))
    session.flush()
    return len(jobs)
