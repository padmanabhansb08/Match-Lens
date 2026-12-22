from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.api.errors import ApiError
from app.api.schemas import ProfileIn
from app.core.db import get_db
from app.eligibility.engine import Candidate
from app.models.tables import CandidateProfile, CandidateProject, CandidateSkill, ProfileVersion, Skill, User
from app.ranking.pipeline import RankingProfile

router = APIRouter(prefix="/profiles", tags=["profiles"])


def get_profile(db: Session, user: User) -> CandidateProfile | None:
    return db.scalars(select(CandidateProfile).where(CandidateProfile.user_id == user.id)).first()


def skills_of(db: Session, p: CandidateProfile) -> list[str]:
    return sorted(db.scalars(select(Skill.name).join(CandidateSkill, CandidateSkill.skill_id == Skill.id)
                             .where(CandidateSkill.profile_id == p.id)))


def projects_of(db: Session, p: CandidateProfile) -> list[dict[str, Any]]:
    return [{"title": r.title, "description": r.description} for r in db.scalars(
        select(CandidateProject).where(CandidateProject.profile_id == p.id).order_by(CandidateProject.id))]


def profile_out(db: Session, p: CandidateProfile) -> dict[str, Any]:
    return {"graduation_year": p.graduation_year, "country": p.country, "degree": p.degree,
            "experience_years": p.experience_years, "available_months": p.available_months,
            "work_authorization": list(p.work_authorization or []), "summary": p.summary,
            "interest_text": p.interest_text, "skills": skills_of(db, p), "projects": projects_of(db, p),
            "preferred_locations": list(p.preferred_locations or []), "work_style": p.work_style,
            "open_to_remote": p.open_to_remote, "remote_only": p.remote_only, "version": p.version}


def ranking_profile(db: Session, p: CandidateProfile) -> RankingProfile:
    pj = " ".join(f"{x['title']}. {x['description'] or ''}".strip() for x in projects_of(db, p)) or None
    return RankingProfile(
        candidate=Candidate(graduation_year=p.graduation_year, country=p.country, remote_only=p.remote_only,
                            skills=set(skills_of(db, p)), experience_years=p.experience_years,
                            work_authorization=set(p.work_authorization or []), degree=p.degree,
                            available_months=p.available_months),
        interest_text=p.interest_text or p.summary, projects_text=pj,
        preferred_locations=list(p.preferred_locations or []), work_style=p.work_style,
        open_to_remote=p.open_to_remote)


SCALARS = ("graduation_year", "country", "degree", "experience_years", "available_months", "work_authorization",
           "summary", "interest_text", "preferred_locations", "work_style", "open_to_remote", "remote_only")


def _apply(db: Session, p: CandidateProfile, data: dict[str, Any]) -> None:
    for k in SCALARS:
        if k in data and data[k] is not None:
            setattr(p, k, data[k])
    db.flush()
    if data.get("skills") is not None:
        db.query(CandidateSkill).filter(CandidateSkill.profile_id == p.id).delete()
        for name in data["skills"]:
            n = name.lower()
            sk = db.scalars(select(Skill).where(Skill.name == n)).first()
            if sk is None:
                sk = Skill(name=n)
                db.add(sk)
                db.flush()
            db.add(CandidateSkill(profile_id=p.id, skill_id=sk.id, source="user", confirmed=True))
    if data.get("projects") is not None:
        db.query(CandidateProject).filter(CandidateProject.profile_id == p.id).delete()
        for pr in data["projects"]:
            db.add(CandidateProject(profile_id=p.id, title=pr["title"], description=pr.get("description"),
                                    source="user", confirmed=True))
    db.flush()


def _snapshot(db: Session, p: CandidateProfile) -> None:
    db.add(ProfileVersion(profile_id=p.id, version=p.version, snapshot=profile_out(db, p)))


@router.post("", status_code=201)
def create_profile(body: ProfileIn, user: User = Depends(current_user), db: Session = Depends(get_db)
                   ) -> dict[str, Any]:
    if get_profile(db, user):
        raise ApiError(409, "profile_exists", "A profile already exists; use PATCH /profiles/me.")
    p = CandidateProfile(user_id=user.id, work_authorization=[], preferred_locations=[], version=1)
    db.add(p)
    db.flush()
    _apply(db, p, body.model_dump(exclude_unset=True))
    _snapshot(db, p)
    db.commit()
    return profile_out(db, p)


@router.get("/me")
def read_profile(user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    p = get_profile(db, user)
    if p is None:
        raise ApiError(404, "profile_not_found", "No profile yet. Create one with POST /profiles.")
    return profile_out(db, p)


@router.patch("/me")
def update_profile(body: ProfileIn, user: User = Depends(current_user), db: Session = Depends(get_db)
                   ) -> dict[str, Any]:
    p = get_profile(db, user)
    if p is None:
        raise ApiError(404, "profile_not_found", "No profile yet. Create one with POST /profiles.")
    data = body.model_dump(exclude_unset=True)
    if not data:
        raise ApiError(422, "empty_update", "Nothing to update.")
    _apply(db, p, data)
    p.version += 1
    _snapshot(db, p)
    db.commit()
    return profile_out(db, p)
