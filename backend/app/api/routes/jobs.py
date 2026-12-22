import time
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from app.api.deps import Services, admin_user, current_user, rate_limit, services, settings_dep
from app.api.errors import ApiError
from app.api.schemas import ImportIn
from app.core.config import Settings
from app.core.db import get_db
from app.ingestion.importer import import_jobs
from app.models.tables import Company, Job, JobSkill, JobSource, JobVersion, Skill, User
from app.retrieval import search

router = APIRouter(prefix="/jobs", tags=["jobs"])
SORTS = {"published_at": Job.published_at, "title": Job.title, "created_at": Job.created_at, "id": Job.id}


def job_summary(j: Job, company: str | None = None) -> dict[str, Any]:
    return {"id": j.id, "external_id": j.external_id, "title": j.title, "company": company,
            "location": j.location, "country": j.country, "remote_policy": j.remote_policy,
            "employment_type": j.employment_type, "source_url": j.source_url,
            "application_url": j.application_url, "published_at": j.published_at, "expires_at": j.expires_at,
            "is_active": j.is_active, "last_verified_at": j.last_verified_at}


def _source_or_404(db: Session, name: str) -> JobSource:
    src = db.scalars(select(JobSource).where(JobSource.name == name)).first()
    if src is None:
        raise ApiError(404, "source_not_found", "Unknown job source.")
    return src


@router.get("")
def list_jobs(page: int = Query(1, ge=1, le=10_000), page_size: int = Query(20, ge=1, le=100),
              sort: Literal["published_at", "title", "created_at", "id"] = "published_at",
              order: Literal["asc", "desc"] = "desc", remote_policy: str | None = Query(None, max_length=24),
              country: str | None = Query(None, min_length=2, max_length=2),
              company: str | None = Query(None, max_length=120),
              active: bool = True, source: str | None = Query(None, max_length=80),
              user: User = Depends(current_user), db: Session = Depends(get_db),
              s: Settings = Depends(settings_dep)) -> dict[str, Any]:
    src = _source_or_404(db, source or s.job_source)
    q = select(Job, Company.name).join(Company, Company.id == Job.company_id).where(
        Job.source_id == src.id, Job.duplicate_of_id.is_(None))
    if active:
        q = q.where(Job.is_active.is_(True))
    if remote_policy:
        q = q.where(Job.remote_policy == remote_policy)
    if country:
        q = q.where(Job.country == country.upper())
    if company:
        q = q.where(Company.name.ilike(f"%{company}%"))
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    col = SORTS[sort]
    rows = db.execute(q.order_by((asc if order == "asc" else desc)(col).nulls_last(), Job.id)
                      .limit(page_size).offset((page - 1) * page_size)).all()
    return {"items": [job_summary(j, c) for j, c in rows], "total": total, "page": page, "page_size": page_size}


@router.get("/search", dependencies=[Depends(rate_limit("search", 60, 60, per="user"))])
def search_jobs(q: str = Query(..., min_length=1, max_length=500),
                method: Literal["keyword", "semantic", "hybrid"] = "hybrid", k: int = Query(10, ge=1, le=50),
                source: str | None = Query(None, max_length=80), user: User = Depends(current_user),
                db: Session = Depends(get_db), s: Settings = Depends(settings_dep),
                svc: Services = Depends(services)) -> dict[str, Any]:
    src = _source_or_404(db, source or s.job_source)
    emb = svc.embedder(s) if method != "keyword" else None
    degraded = None
    used = method
    t0 = time.perf_counter()
    if method != "keyword" and emb is None:
        used, degraded = "keyword", "semantic_unavailable: fell back to keyword search"
    if used == "keyword":
        ids = [(e, None) for e in search.fts_search(db, q, src.name, k)]
    elif used == "semantic":
        ids = search.semantic_search(db, emb, q, src.name, k)
    else:
        ids = [(e, None) for e in search.hybrid_search(db, emb, q, src.name, k, rrf_k=s.rrf_k)]
    latency = (time.perf_counter() - t0) * 1000
    ext = [e for e, _ in ids]
    rows = {j.external_id: (j, c) for j, c in db.execute(
        select(Job, Company.name).join(Company, Company.id == Job.company_id)
        .where(Job.source_id == src.id, Job.external_id.in_(ext)))}
    return {"query_method": method, "method_used": used, "degraded": degraded, "latency_ms": round(latency, 2),
            "results": [{"rank": i + 1, "similarity": sim, "job": job_summary(*rows[e])}
                        for i, (e, sim) in enumerate(ids) if e in rows]}


@router.get("/{job_id}")
def get_job(job_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    row = db.execute(select(Job, Company.name).join(Company, Company.id == Job.company_id)
                     .where(Job.id == job_id)).first()
    if row is None:
        raise ApiError(404, "job_not_found", "Job not found.")
    j, company = row
    skills = [{"name": n, "required": r, "evidence": e} for n, r, e in db.execute(
        select(Skill.name, JobSkill.required, JobSkill.evidence).join(JobSkill, JobSkill.skill_id == Skill.id)
        .where(JobSkill.job_id == j.id).order_by(JobSkill.required.desc(), Skill.name))]
    return {**job_summary(j, company), "description": j.cleaned_description, "skills": skills,
            "requirements": {"allowed_graduation_years": j.allowed_graduation_years,
                             "eligible_countries": j.eligible_countries, "min_experience_years": j.min_experience_years,
                             "required_degrees": j.required_degrees, "duration_months": j.duration_months},
            "field_evidence": j.field_evidence, "extraction_confidence": j.extraction_confidence,
            "duplicate_of_id": j.duplicate_of_id}


@router.get("/{job_id}/versions")
def job_versions(job_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    if db.get(Job, job_id) is None:
        raise ApiError(404, "job_not_found", "Job not found.")
    rows = db.scalars(select(JobVersion).where(JobVersion.job_id == job_id).order_by(JobVersion.version)).all()
    return {"items": [{"version": v.version, "created_at": v.created_at, "content_hash": v.content_hash,
                       "change_summary": v.change_summary} for v in rows]}


@router.post("/import", status_code=201, dependencies=[Depends(rate_limit("import", 10, 3600, per="user"))])
def import_endpoint(body: ImportIn, admin: User = Depends(admin_user), db: Session = Depends(get_db),
                    s: Settings = Depends(settings_dep)) -> dict[str, Any]:
    """Admin only. Idempotent: re-posting the same records changes nothing. URL fetching is intentionally
    NOT offered here (no SSRF-safe fetcher exists yet)."""
    if len(body.records) > s.max_import_records:
        raise ApiError(413, "too_many_records", f"At most {s.max_import_records} records per request.")
    st = import_jobs(db, source_name=body.source_name, kind=body.kind, records=body.records,
                     synthetic=body.synthetic)
    db.commit()
    return {"created": st.created, "updated": st.updated, "unchanged": st.unchanged, "rejected": st.rejected,
            "duplicates_linked": st.duplicates_linked, "duplicate_candidates": st.duplicate_candidates,
            "errors": st.errors[:50]}
