from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import and_, or_, select, text
from sqlalchemy.orm import Session

from app.api.deps import admin_user, current_user, rate_limit
from app.api.errors import ApiError
from app.api.routes.jobs import job_summary
from app.api.schemas import FeedbackIn, ResolveIn
from app.core.db import get_db
from app.feedback import policy as P
from app.memory.store import MemoryStore
from app.models.tables import (
    Company,
    EligibilityDecisionRow,
    Feedback,
    Job,
    Recommendation,
    RecommendationRun,
    SavedJob,
    User,
)
from app.ranking.pipeline import _job_skill_sets, job_attrs

router = APIRouter(prefix="/feedback", tags=["feedback"])
DISMISSING = tuple(a for a, s in P.SPECS.items() if s.dismisses)
TRIAGE = ("ranking_failure", "eligibility_failure", "explanation_failure", "data_quality", "other")


def active_clause(now: datetime):  # type: ignore[no-untyped-def]
    return and_(Feedback.undone_at.is_(None), or_(Feedback.expires_at.is_(None), Feedback.expires_at > now))


def dismissed_external_ids(db: Session, user_id: int, now: datetime) -> set[str]:
    rows = db.execute(select(Job.external_id).join(Feedback, Feedback.job_id == Job.id).where(
        Feedback.user_id == user_id, Feedback.action.in_(DISMISSING), active_clause(now)))
    return {r[0] for r in rows if r[0]}


def saved_job_ids(db: Session, user_id: int) -> set[int]:
    return {r[0] for r in db.execute(select(SavedJob.job_id).where(SavedJob.user_id == user_id))}


def _out(fb: Feedback, job: Job | None = None, company: str | None = None) -> dict[str, Any]:
    now = datetime.now(UTC)
    return {"id": fb.id, "action": fb.action, "classification": fb.classification, "scope": fb.scope,
            "job": job_summary(job, company) if job else None, "recommendation_id": fb.recommendation_id,
            "comment": fb.comment, "created_at": fb.created_at, "expires_at": fb.expires_at,
            "undone": fb.undone_at is not None,
            "active": fb.undone_at is None and (fb.expires_at is None or fb.expires_at > now),
            "consent_share": fb.consent_share, "resolved": fb.resolved_at is not None}


def _rejections(db: Session, user_id: int, now: datetime) -> list[tuple[int, str, dict, datetime]]:
    rows = db.scalars(select(Feedback).where(Feedback.user_id == user_id, Feedback.job_id.is_not(None),
                                             active_clause(now), Feedback.classification.in_(
                                                 ("item_rejection", "ranking_failure"))))
    return [(r.job_id, r.action, r.detail or {}, r.created_at) for r in rows]


def _suggestions(db: Session, user: User, now: datetime) -> list[dict[str, Any]]:
    sug = P.suggest(_rejections(db, user.id, now), MemoryStore(db).active(user.id, now), now)
    return [{"clause": s.clause, "intent": s.intent, "reason": s.reason, "evidence_count": s.evidence_count,
             "how_to_apply": "POST /api/v1/profiles/preferences/confirm with {clause, intent}"} for s in sug]


@router.post("", status_code=201, dependencies=[Depends(rate_limit("feedback", 60, 60, per="user"))])
def create(body: FeedbackIn, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    now = datetime.now(UTC)
    spec = P.SPECS[body.action]
    job_id, rec_id = body.job_id, body.recommendation_id
    if rec_id is not None:
        rec = db.get(Recommendation, rec_id)
        run = db.get(RecommendationRun, rec.run_id) if rec else None
        if rec is None or run is None or run.user_id != user.id:
            raise ApiError(404, "recommendation_not_found", "Recommendation not found.")
        if job_id is not None and job_id != rec.job_id:
            raise ApiError(422, "mismatch", "job_id does not belong to that recommendation.")
        job_id = rec.job_id
    if job_id is None:
        raise ApiError(422, "target_required", "Give a recommendation_id or a job_id.")
    job = db.get(Job, job_id)
    if job is None:
        raise ApiError(404, "job_not_found", "Job not found.")
    if body.scope == "temporary" and not spec.dismisses:
        raise ApiError(422, "scope_not_applicable", "Only actions that hide a job can be temporary.")
    if body.action == "incorrect_eligibility" and rec_id is None:
        raise ApiError(422, "recommendation_required", "Eligibility reports must reference a recommendation.")
    try:
        detail = P.derive_detail(body.action, job_attrs(job, _job_skill_sets(db, [job.id]).get(job.id)),
                                 body.reason.model_dump() if body.reason else None)
    except P.FeedbackError as e:
        raise ApiError(422, "invalid_reason", str(e)) from None

    dup = db.scalars(select(Feedback).where(Feedback.user_id == user.id, Feedback.job_id == job_id,
                                            Feedback.action == body.action, active_clause(now))).first()
    if dup is not None:                                  # idempotent: the same report twice is one report
        return {**_out(dup), "already_recorded": True, "suggestions": _suggestions(db, user, now)}
    fb = Feedback(user_id=user.id, job_id=job_id, recommendation_id=rec_id, action=body.action,
                  scope=body.scope, comment=body.comment, is_test_data=user.is_demo,
                  classification=spec.classification, detail=detail,
                  expires_at=P.expiry(body.scope, body.temporary_days, now) if spec.dismisses else None,
                  consent_share=body.consent_share)
    db.add(fb)
    if body.action == "save" and db.get(SavedJob, (user.id, job_id)) is None:
        db.add(SavedJob(user_id=user.id, job_id=job_id))
    db.flush()
    sug = _suggestions(db, user, now)
    db.commit()
    return {**_out(fb), "effect": {"hidden_from_future_recommendations": spec.dismisses,
                                   "saved": body.action == "save", "preferences_changed": False},
            "suggestions": sug}


@router.get("")
def list_feedback(active: bool = True, action: str | None = Query(None, max_length=32),
                  limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                  user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    now = datetime.now(UTC)
    q = select(Feedback, Job, Company.name).join(Job, Job.id == Feedback.job_id, isouter=True).join(
        Company, Company.id == Job.company_id, isouter=True).where(Feedback.user_id == user.id)
    if active:
        q = q.where(active_clause(now))
    if action:
        q = q.where(Feedback.action == action)
    rows = db.execute(q.order_by(Feedback.id.desc()).limit(limit).offset(offset)).all()
    return {"items": [_out(f, j, c) for f, j, c in rows]}


@router.get("/suggestions")
def suggestions(user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    """Preference changes the repeated feedback might justify. NOTHING here is applied."""
    return {"items": _suggestions(db, user, datetime.now(UTC)), "applied_automatically": False}


@router.delete("/{fb_id}")
def undo(fb_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    fb = db.get(Feedback, fb_id)
    if fb is None or fb.user_id != user.id:
        raise ApiError(404, "feedback_not_found", "Feedback not found.")
    if fb.undone_at is not None:
        return {"id": fb.id, "undone": True, "already": True}
    fb.undone_at = datetime.now(UTC)
    if fb.action == "save" and not db.scalars(select(Feedback).where(
            Feedback.user_id == user.id, Feedback.job_id == fb.job_id, Feedback.action == "save",
            Feedback.undone_at.is_(None), Feedback.id != fb.id)).first():
        sj = db.get(SavedJob, (user.id, fb.job_id))
        if sj is not None:
            db.delete(sj)
    db.commit()
    return {"id": fb.id, "undone": True, "restored_to_recommendations": P.SPECS[fb.action].dismisses}


# ------------------------------------------------------------------------------------------- admin
@router.get("/admin/summary")
def admin_summary(include_test: bool = False, admin: User = Depends(admin_user), db: Session = Depends(get_db)
                  ) -> dict[str, Any]:
    """Aggregates over REAL feedback (demo/test accounts are excluded unless include_test=true).
    Free-text comments are not returned here."""
    base = [] if include_test else [Feedback.is_test_data.is_(False)]
    rows = db.scalars(select(Feedback).where(*base)).all()
    by_action: dict[str, int] = {}
    by_class: dict[str, int] = {}
    reasons: dict[str, int] = {}
    outstanding = resolved = 0
    for f in rows:
        by_action[f.action] = by_action.get(f.action, 0) + 1
        by_class[f.classification] = by_class.get(f.classification, 0) + 1
        if f.classification in TRIAGE and f.undone_at is None:
            resolved += f.resolved_at is not None
            outstanding += f.resolved_at is None
        if f.classification == "item_rejection" and f.undone_at is None:
            d = f.detail or {}
            for fam in d.get("families", []):
                reasons[f"role_family:{fam}"] = reasons.get(f"role_family:{fam}", 0) + 1
            if d.get("reason"):
                k = f"{d['reason']['category']}:{d['reason']['value']}"
                reasons[k] = reasons.get(k, 0) + 1
    resurfaced = db.execute(text("""
        select count(*) from feedback f
        join recommendations r on r.job_id = f.job_id
        join recommendation_runs rr on rr.id = r.run_id and rr.user_id = f.user_id and rr.created_at > f.created_at
        where f.undone_at is null and (f.expires_at is null or f.expires_at > rr.created_at)
          and f.action = any(:acts) and (:inc or f.is_test_data = false)
          and r.queue = 'recommended'"""), {"acts": list(DISMISSING), "inc": include_test}).scalar()

    def reports(cls: str) -> list[dict[str, Any]]:
        return [{"id": f.id, "job_id": f.job_id, "recommendation_id": f.recommendation_id,
                 "created_at": f.created_at, "resolved": f.resolved_at is not None,
                 "has_shareable_comment": bool(f.consent_share and f.comment)}
                for f in rows if f.classification == cls and f.undone_at is None][-50:]
    return {"include_test_data": include_test, "total": len(rows), "by_action": by_action,
            "by_classification": by_class, "top_rejection_reasons": sorted(
                reasons.items(), key=lambda kv: (-kv[1], kv[0]))[:15],
            "triage": {"outstanding": outstanding, "resolved": resolved},
            "incorrect_eligibility_reports": reports("eligibility_failure"),
            "unsupported_explanation_reports": reports("explanation_failure"),
            "invariant_dismissed_jobs_resurfaced": resurfaced,
            "note": "invariant_dismissed_jobs_resurfaced must be 0: a dismissed job reappearing in a later run "
                    "is a bug."}


@router.patch("/admin/{fb_id}/resolve")
def resolve(fb_id: int, body: ResolveIn, admin: User = Depends(admin_user), db: Session = Depends(get_db)
            ) -> dict[str, Any]:
    fb = db.get(Feedback, fb_id)
    if fb is None:
        raise ApiError(404, "feedback_not_found", "Feedback not found.")
    fb.resolved_at, fb.resolution_note = datetime.now(UTC), body.note
    db.commit()
    return {"id": fb.id, "resolved": True}


@router.post("/admin/{fb_id}/regression-case")
def regression_case(fb_id: int, admin: User = Depends(admin_user), db: Session = Depends(get_db)
                    ) -> dict[str, Any]:
    """Turn a failure report into an anonymised test case - only if the reporting user consented."""
    fb = db.get(Feedback, fb_id)
    if fb is None or fb.job_id is None:
        raise ApiError(404, "feedback_not_found", "Feedback not found.")
    if not fb.consent_share:
        raise ApiError(409, "no_consent", "The user did not consent to sharing this report as a test case.")
    if fb.classification not in TRIAGE:
        raise ApiError(422, "not_a_failure_report", "Only failure/data-quality reports become regression cases.")
    job = db.get(Job, fb.job_id)
    from app.api.routes.profiles import get_profile, skills_of
    owner = db.get(User, fb.user_id)
    prof = get_profile(db, owner) if owner else None
    elig = db.scalars(select(EligibilityDecisionRow).where(
        EligibilityDecisionRow.job_id == fb.job_id,
        EligibilityDecisionRow.run_id == (db.get(Recommendation, fb.recommendation_id).run_id
                                          if fb.recommendation_id else -1))).first()
    return {"case_id": f"fb-{fb.id}", "type": fb.classification, "action": fb.action,
            "provenance": ("demo/test-account feedback" if fb.is_test_data
                           else "real user feedback (consented, anonymised)"),
            "job": {"external_id": job.external_id, "title": job.title, "text": job.cleaned_description,
                    "extracted_requirements": {"allowed_graduation_years": job.allowed_graduation_years,
                                               "eligible_countries": job.eligible_countries,
                                               "remote_policy": job.remote_policy,
                                               "min_experience_years": job.min_experience_years}},
            "candidate_facts": ({"graduation_year": prof.graduation_year, "country": prof.country,
                                 "skills": skills_of(db, prof), "work_style": prof.work_style} if prof else None),
            "system_decision": {"eligibility": elig.status, "rules": elig.rule_results} if elig else None,
            "user_comment": fb.comment, "expected_behaviour": "TO BE LABELLED by a reviewer before use",
            "excluded_on_purpose": ["user id", "email", "free-text profile fields", "session data"]}
