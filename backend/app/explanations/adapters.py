"""Glue between the database / ranking pipeline and the pure explanation module."""
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.explanations.schemas import JobDoc, ProfileFacts, ScoreInfo, SkillRef
from app.models.tables import Job, JobSkill, Skill
from app.ranking.pipeline import RankingProfile, Scored

FIELDS = ("allowed_graduation_years", "eligible_countries", "remote_policy", "min_experience_years",
          "required_degrees", "duration_months", "location")


def job_to_doc(s: Session, job: Job) -> JobDoc:
    skills = [SkillRef(name, req, ev) for name, req, ev in s.execute(
        select(Skill.name, JobSkill.required, JobSkill.evidence).join(JobSkill, JobSkill.skill_id == Skill.id)
        .where(JobSkill.job_id == job.id).order_by(Skill.name))]
    return JobDoc(doc_id=f"job:{job.external_id}@{job.content_hash[:8]}", title=job.title,
                  text=f"{job.title}\n{job.cleaned_description}",
                  fields={f: getattr(job, f) for f in FIELDS}, skills=skills,
                  field_evidence=job.field_evidence or {})


def profile_to_facts(p: RankingProfile) -> ProfileFacts:
    c = p.candidate
    return ProfileFacts(graduation_year=c.graduation_year, country=c.country, remote_only=c.remote_only,
                        experience_years=c.experience_years, skills={s.lower() for s in c.skills},
                        interest_text=p.interest_text, projects_text=p.projects_text, work_style=p.work_style,
                        preferred_locations=list(p.preferred_locations))


def score_info(sc: Scored) -> ScoreInfo:
    return ScoreInfo(sc.score, sc.coverage, sc.features, sc.contributions)
