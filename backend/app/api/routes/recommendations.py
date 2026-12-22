from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import Services, current_user, rate_limit, services, settings_dep
from app.api.errors import ApiError
from app.api.routes.feedback import dismissed_external_ids, saved_job_ids
from app.api.routes.jobs import job_summary
from app.api.routes.profiles import get_profile, ranking_profile, skills_of
from app.api.schemas import CompareIn, GenerateIn
from app.core.config import Settings
from app.core.db import get_db
from app.eligibility.engine import EligibilityDecision
from app.explanations import adapters
from app.explanations.schemas import ProfileFacts, ScoreInfo
from app.explanations.service import explain
from app.memory.store import MemoryStore
from app.models.tables import (
    Company,
    EligibilityDecisionRow,
    Job,
    JobSource,
    Recommendation,
    RecommendationRun,
    User,
)
from app.ranking import pipeline
from app.ranking.config import RankingConfig
from app.ranking.zero_match import ZeroMatch

router = APIRouter(prefix="/recommendations", tags=["recommendations"])

WHY_EMPTY = {
    ZeroMatch.NO_ELIGIBLE_JOBS: "Every retrieved job conflicts with a confirmed eligibility requirement (for example a "
                                "graduation-year or location rule). Nothing was hidden: see the excluded counts.",
    ZeroMatch.NO_RELEVANT_JOBS: "Eligible jobs exist, but none scored above the relevance threshold for your profile.",
    ZeroMatch.INSUFFICIENT_INFORMATION: "Possible matches exist but their postings do not state enough to confirm "
                                        "eligibility. They are in the verification queue.",
    ZeroMatch.PREFERENCES_TOO_RESTRICTIVE: "Your saved hard preferences exclude every otherwise-eligible job. "
                                           "You can review or edit them in Memory.",
    ZeroMatch.DATA_SOURCE_FAILURE: "The job database is empty or unreachable. This is a system problem, not a result.",
    ZeroMatch.RETRIEVAL_FAILURE: "Search failed. This is a system problem, not evidence that no jobs match.",
    ZeroMatch.INSUFFICIENT_COVERAGE: "Too few jobs are indexed to give a meaningful answer.",
    ZeroMatch.STALE_DATA: "Job data is out of date, so an empty list may be wrong.",
}


def _funnel(f: Any) -> dict[str, Any]:
    d = asdict(f)
    d["scope_note"] = ("corpus_* counts cover the whole job source; retrieved, ineligible, needs_verification, "
                       "preference_excluded, below_threshold and diversity_suppressed cover only the retrieved "
                       "candidate pool")
    return d


def _item(rec: Recommendation, job: Job, company: str | None, elig: EligibilityDecisionRow | None,
          saved: bool = False) -> dict[str, Any]:
    f = rec.features or {}
    return {"recommendation_id": rec.id, "saved": saved, "queue": rec.queue, "rank": rec.rank, "score": rec.score,
            "coverage": f.get("coverage"), "retrieval_rank": f.get("retrieval_rank"),
            "features": f.get("features"), "contributions": f.get("contributions"),
            "job": job_summary(job, company),
            "eligibility": {"status": elig.status, "rules": elig.rule_results} if elig else None}


def _run_payload(db: Session, run: RecommendationRun) -> dict[str, Any]:
    rows = db.execute(select(Recommendation, Job, Company.name).join(Job, Job.id == Recommendation.job_id)
                      .join(Company, Company.id == Job.company_id).where(Recommendation.run_id == run.id)
                      .order_by(Recommendation.queue.desc(), Recommendation.rank)).all()
    eligs = {e.job_id: e for e in db.scalars(select(EligibilityDecisionRow).where(
        EligibilityDecisionRow.run_id == run.id))}
    saved = saved_job_ids(db, run.user_id)
    items = [_item(r, j, c, eligs.get(j.id), j.id in saved) for r, j, c in rows]
    zm = run.zero_match_category
    return {"run_id": run.id, "created_at": run.created_at, "config": run.config, "funnel": run.funnel,
            "zero_match_category": zm, "latency_ms": run.latency_ms,
            "why_empty": WHY_EMPTY.get(ZeroMatch(zm)) if zm and zm != ZeroMatch.NOT_ZERO else None,
            "recommended": [i for i in items if i["queue"] == "recommended"],
            "verification_queue": [i for i in items if i["queue"] == "verification"]}


def _own_run(db: Session, user: User, run_id: int | None) -> RecommendationRun:
    q = select(RecommendationRun).where(RecommendationRun.user_id == user.id)
    run = db.get(RecommendationRun, run_id) if run_id else db.scalars(q.order_by(RecommendationRun.id.desc())).first()
    if run is None or run.user_id != user.id:
        raise ApiError(404, "run_not_found", "No recommendation run found. Generate one first.")
    return run


def _own_rec(db: Session, user: User, rec_id: int) -> tuple[Recommendation, RecommendationRun]:
    rec = db.get(Recommendation, rec_id)
    run = db.get(RecommendationRun, rec.run_id) if rec else None
    if rec is None or run is None or run.user_id != user.id:        # same 404 whether missing or someone else's
        raise ApiError(404, "recommendation_not_found", "Recommendation not found.")
    return rec, run


@router.post("/generate", status_code=201, dependencies=[Depends(rate_limit("generate", 20, 60, per="user"))])
def generate(body: GenerateIn, user: User = Depends(current_user), db: Session = Depends(get_db),
             s: Settings = Depends(settings_dep), svc: Services = Depends(services)) -> dict[str, Any]:
    prof = get_profile(db, user)
    if prof is None:
        raise ApiError(409, "profile_required", "Create a profile first (POST /profiles).")
    rp = ranking_profile(db, prof)
    rp.dismissed_job_ids = dismissed_external_ids(db, user.id, datetime.now(UTC))   # hidden, not re-ranked
    query = body.query or prof.interest_text or " ".join(skills_of(db, prof))
    if not query.strip():
        raise ApiError(422, "query_required", "Provide a query, or add interest text or skills to your profile.")
    src = body.source or s.job_source
    if db.scalars(select(JobSource).where(JobSource.name == src)).first() is None:
        raise ApiError(404, "source_not_found", "Unknown job source.")
    now = datetime.now(UTC)
    memory = MemoryStore(db).active(user.id, now) if body.use_memory else None
    cfg = RankingConfig(top_n=body.top_n)
    res = pipeline.recommend(db, svc.embedder(s), rp, query, src, cfg, now, memory=memory)

    run = RecommendationRun(user_id=user.id, config={**cfg.model_dump(), "query": query, "source": src,
                                                     "degraded": res.degraded, "used_memory": bool(memory)},
                            funnel=_funnel(res.funnel), zero_match_category=res.zero_match.value,
                            latency_ms=res.latency_ms)
    db.add(run)
    db.flush()
    wanted = {x.job_id for x in res.recommended + res.verification} | {e for e, _ in res.excluded_ineligible}
    jobs = {j.external_id: j for j in db.scalars(select(Job).join(JobSource).where(
        JobSource.name == src, Job.external_id.in_(wanted)))} if wanted else {}
    for queue, scored in (("recommended", res.recommended), ("verification", res.verification)):
        for i, sc in enumerate(scored, 1):
            j = jobs[sc.job_id]
            db.add(Recommendation(run_id=run.id, job_id=j.id, rank=i if queue == "recommended" else None,
                                  queue=queue, score=sc.score,
                                  features={"features": sc.features, "contributions": sc.contributions,
                                            "coverage": sc.coverage, "retrieval_rank": sc.retrieval_rank}))
            db.add(EligibilityDecisionRow(run_id=run.id, job_id=j.id, status=sc.eligibility.status.value,
                                          rule_results=[r.model_dump(mode="json") for r in sc.eligibility.results],
                                          rule_version="1.0.0"))
    for e, dec in res.excluded_ineligible:
        db.add(EligibilityDecisionRow(run_id=run.id, job_id=jobs[e].id, status=dec.status.value,
                                      rule_results=[r.model_dump(mode="json") for r in dec.results],
                                      rule_version="1.0.0"))
    db.commit()
    out = _run_payload(db, run)
    out["degraded"] = res.degraded
    out["excluded_ineligible"] = [{"job_id": jobs[e].id, "title": jobs[e].title,
                                   "blocking_rules": [r.model_dump(mode="json") for r in d.blocking]}
                                  for e, d in res.excluded_ineligible]
    return out


@router.get("")
def latest(run_id: int | None = Query(None), user: User = Depends(current_user), db: Session = Depends(get_db)
           ) -> dict[str, Any]:
    return _run_payload(db, _own_run(db, user, run_id))


@router.get("/diagnostics")
def diagnostics(run_id: int | None = Query(None), user: User = Depends(current_user),
                db: Session = Depends(get_db)) -> dict[str, Any]:
    run = _own_run(db, user, run_id)
    zm = run.zero_match_category
    return {"run_id": run.id, "zero_match_category": zm, "funnel": run.funnel,
            "why_empty": WHY_EMPTY.get(ZeroMatch(zm)) if zm and zm != ZeroMatch.NOT_ZERO else None,
            "is_system_problem": zm in (ZeroMatch.RETRIEVAL_FAILURE, ZeroMatch.DATA_SOURCE_FAILURE,
                                        ZeroMatch.STALE_DATA, ZeroMatch.INSUFFICIENT_COVERAGE),
            "degraded": (run.config or {}).get("degraded", [])}


@router.get("/{rec_id}")
def detail(rec_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    rec, run = _own_rec(db, user, rec_id)
    job = db.get(Job, rec.job_id)
    company = db.get(Company, job.company_id).name
    elig = db.scalars(select(EligibilityDecisionRow).where(
        EligibilityDecisionRow.run_id == run.id, EligibilityDecisionRow.job_id == job.id)).first()
    return {**_item(rec, job, company, elig, job.id in saved_job_ids(db, user.id)), "run_id": run.id}


def _explanation(db: Session, user: User, rec_id: int, s: Settings, svc: Services):  # type: ignore[no-untyped-def]
    rec, run = _own_rec(db, user, rec_id)
    job = db.get(Job, rec.job_id)
    prof = get_profile(db, user)
    if prof is None:
        raise ApiError(409, "profile_required", "The profile no longer exists.")
    elig_row = db.scalars(select(EligibilityDecisionRow).where(
        EligibilityDecisionRow.run_id == run.id, EligibilityDecisionRow.job_id == job.id)).first()
    elig = EligibilityDecision.model_validate({"status": elig_row.status, "results": elig_row.rule_results})
    f = rec.features or {}
    facts: ProfileFacts = adapters.profile_to_facts(ranking_profile(db, prof))
    return explain(adapters.job_to_doc(db, job), facts,
                   ScoreInfo(rec.score or 0.0, f.get("coverage", 0.0), f.get("features", {}),
                             f.get("contributions", {})), elig, job.external_id or str(job.id), svc.llm(s)), job


@router.get("/{rec_id}/explanation", dependencies=[Depends(rate_limit("explain", 60, 60, per="user"))])
def explanation(rec_id: int, user: User = Depends(current_user), db: Session = Depends(get_db),
                s: Settings = Depends(settings_dep), svc: Services = Depends(services)) -> dict[str, Any]:
    e, _ = _explanation(db, user, rec_id, s, svc)
    sections: dict[str, list] = {}
    for c in e.claims:
        sections.setdefault(c.section, []).append(c.model_dump(mode="json"))
    return {"recommendation_id": rec_id, "method": e.method, "fallback_reason": e.fallback_reason,
            "sections": sections, "rejected_claims": len(e.rejected), "disclaimer": e.disclaimer}


@router.get("/{rec_id}/evidence")
def evidence(rec_id: int, user: User = Depends(current_user), db: Session = Depends(get_db),
             s: Settings = Depends(settings_dep), svc: Services = Depends(services)) -> dict[str, Any]:
    e, job = _explanation(db, user, rec_id, s, svc)
    items = [{"claim_id": c.id, "section": c.section, "status": c.status, "absent_field": c.absent_field,
              "candidate_evidence": c.candidate_evidence.model_dump() if c.candidate_evidence else None,
              "job_evidence": c.job_evidence.model_dump() if c.job_evidence else None} for c in e.claims]
    return {"recommendation_id": rec_id, "job_id": job.id, "items": items,
            "note": "Excerpts are verbatim from the stored job text at the given character offsets."}


@router.post("/compare")
def compare(body: CompareIn, user: User = Depends(current_user), db: Session = Depends(get_db),
            s: Settings = Depends(settings_dep), svc: Services = Depends(services)) -> dict[str, Any]:
    cols = []
    for rid in dict.fromkeys(body.recommendation_ids):
        rec, run = _own_rec(db, user, rid)
        e, job = _explanation(db, user, rid, s, svc)
        elig = db.scalars(select(EligibilityDecisionRow).where(
            EligibilityDecisionRow.run_id == run.id, EligibilityDecisionRow.job_id == job.id)).first()
        claims = e.claims

        def by(sec: str, claims=claims):  # type: ignore[no-untyped-def]
            return [c for c in claims if c.section == sec]
        cols.append({"recommendation_id": rid, "job": job_summary(job, db.get(Company, job.company_id).name),
                     "score": rec.score, "queue": rec.queue, "eligibility": elig.status if elig else None,
                     "strengths": [c.text for c in by("strengths")],
                     "missing_skills": [c.text for c in by("missing")],
                     "uncertain": [c.text for c in by("uncertain")], "conflicts": [c.text for c in by("conflicts")],
                     "evidence_items": sum(1 for c in e.claims if c.job_evidence),
                     "explanation_method": e.method})
    if len(cols) < 2:
        raise ApiError(422, "need_two", "Provide at least two distinct recommendation ids.")
    return {"columns": cols}
