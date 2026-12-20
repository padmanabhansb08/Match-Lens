"""Deterministic eligibility engine.

No LLM, no similarity scores. An LLM may *extract* job requirements upstream, but
decisions here are pure functions of (candidate, requirements) so they are reproducible.

Policy (see DECISIONS.md):
* Unknown never becomes False: a missing candidate fact or missing job field yields
  NEEDS_VERIFICATION only when the rule is decisive for that job; otherwise it is skipped.
* A conflict backed by low-confidence extraction is NEEDS_VERIFICATION, not INELIGIBLE.
* Preferred (non-mandatory) skills never cause rejection.
"""
from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

RULE_VERSION = "1.0.0"
MIN_CONFIDENCE_TO_REJECT = 0.6


class Status(StrEnum):
    ELIGIBLE = "ELIGIBLE"
    INELIGIBLE = "INELIGIBLE"
    NEEDS_VERIFICATION = "NEEDS_VERIFICATION"


class Candidate(BaseModel):
    graduation_year: int | None = None
    country: str | None = None
    remote_only: bool = False
    skills: set[str] = Field(default_factory=set)
    experience_years: float | None = None
    work_authorization: set[str] = Field(default_factory=set)  # country codes
    degree: str | None = None
    available_months: int | None = None


class JobRequirements(BaseModel):
    allowed_graduation_years: list[int] | None = None
    eligible_countries: list[str] | None = None
    remote_policy: str | None = None  # remote | hybrid | onsite | remote_exceptional
    required_skills: set[str] = Field(default_factory=set)
    preferred_skills: set[str] = Field(default_factory=set)
    min_experience_years: float | None = None
    required_degrees: list[str] | None = None
    duration_months: int | None = None
    confidence: dict[str, float] = Field(default_factory=dict)  # per-field extraction confidence
    evidence: dict[str, str] = Field(default_factory=dict)  # per-field source excerpt


class RuleResult(BaseModel):
    rule: str
    decision: Status
    candidate_value: object | None
    requirement: object | None
    reason: str
    evidence: str | None = None
    confidence: float = 1.0
    rule_version: str = RULE_VERSION


class EligibilityDecision(BaseModel):
    status: Status
    results: list[RuleResult]

    @property
    def blocking(self) -> list[RuleResult]:
        return [r for r in self.results if r.decision != Status.ELIGIBLE]


def _norm(s: str) -> str:
    return s.strip().lower()


def _conf(job: JobRequirements, field: str) -> float:
    return job.confidence.get(field, 1.0)


def _conflict(job: JobRequirements, field: str, **kw: object) -> RuleResult:
    """Build a result for a detected conflict, downgrading on low extraction confidence."""
    conf = _conf(job, field)
    reason = str(kw.pop("reason"))
    if conf < MIN_CONFIDENCE_TO_REJECT:
        return RuleResult(decision=Status.NEEDS_VERIFICATION, confidence=conf,
                          reason=f"{reason} (extraction confidence {conf:.2f} too low to reject)",
                          evidence=job.evidence.get(field), **kw)  # type: ignore[arg-type]
    return RuleResult(decision=Status.INELIGIBLE, confidence=conf, reason=reason,
                      evidence=job.evidence.get(field), **kw)  # type: ignore[arg-type]


def _ok(rule: str, cand: object, req: object, reason: str, job: JobRequirements,
        field: str) -> RuleResult:
    conf = _conf(job, field)
    if conf < MIN_CONFIDENCE_TO_REJECT:  # an unreliable extraction cannot clear a job either
        return _verify(rule, cand, req,
                       f"{reason} (extraction confidence {conf:.2f} too low to rely on)", job, field)
    return RuleResult(rule=rule, decision=Status.ELIGIBLE, candidate_value=cand,
                      requirement=req, reason=reason, evidence=job.evidence.get(field),
                      confidence=_conf(job, field))


def _verify(rule: str, cand: object, req: object, reason: str, job: JobRequirements,
            field: str) -> RuleResult:
    return RuleResult(rule=rule, decision=Status.NEEDS_VERIFICATION, candidate_value=cand,
                      requirement=req, reason=reason, evidence=job.evidence.get(field),
                      confidence=_conf(job, field))


def graduation_year(c: Candidate, j: JobRequirements) -> RuleResult | None:
    if j.allowed_graduation_years is None:
        return None  # job has no restriction recorded: rule not applicable
    allowed = j.allowed_graduation_years
    if c.graduation_year is None:
        return _verify("graduation_year", None, allowed,
                       "Candidate graduation year unknown.", j, "allowed_graduation_years")
    if c.graduation_year in allowed:
        return _ok("graduation_year", c.graduation_year, allowed,
                   "Graduation year is within the accepted range.", j, "allowed_graduation_years")
    return _conflict(j, "allowed_graduation_years", rule="graduation_year",
                     candidate_value=c.graduation_year, requirement=allowed,
                     reason="Graduation year outside the accepted range.")


def country(c: Candidate, j: JobRequirements) -> RuleResult | None:
    if j.eligible_countries is None:
        return None
    allowed = {_norm(x) for x in j.eligible_countries}
    held = {_norm(x) for x in c.work_authorization} | ({_norm(c.country)} if c.country else set())
    if not held:
        return _verify("country", None, j.eligible_countries,
                       "Candidate country / work authorization unknown.", j, "eligible_countries")
    if held & allowed:
        return _ok("country", sorted(held), j.eligible_countries,
                   "Candidate is in or authorized for an eligible country.",
                   j, "eligible_countries")
    return _conflict(j, "eligible_countries", rule="country", candidate_value=sorted(held),
                     requirement=j.eligible_countries,
                     reason="Candidate country/work authorization not in eligible countries.")


def remote_policy(c: Candidate, j: JobRequirements) -> RuleResult | None:
    if not c.remote_only:
        return None
    pol = j.remote_policy
    if pol is None:
        return _verify("remote_policy", "remote_only", None,
                       "Job remote policy not stated.", j, "remote_policy")
    if pol == "remote":
        return _ok("remote_policy", "remote_only", pol, "Job is remote.", j, "remote_policy")
    if pol == "remote_exceptional":
        return _verify("remote_policy", "remote_only", pol,
                       "Remote work is described as exceptional; confirm with employer.",
                       j, "remote_policy")
    return _conflict(j, "remote_policy", rule="remote_policy", candidate_value="remote_only",
                     requirement=pol, reason=f"Candidate requires remote but job is {pol}.")


def experience(c: Candidate, j: JobRequirements) -> RuleResult | None:
    if j.min_experience_years is None:
        return None
    if c.experience_years is None:
        return _verify("min_experience", None, j.min_experience_years,
                       "Candidate experience unknown.", j, "min_experience_years")
    if c.experience_years >= j.min_experience_years:
        return _ok("min_experience", c.experience_years, j.min_experience_years,
                   "Experience requirement met.", j, "min_experience_years")
    return _conflict(j, "min_experience_years", rule="min_experience",
                     candidate_value=c.experience_years, requirement=j.min_experience_years,
                     reason="Less experience than the stated minimum.")


def degree(c: Candidate, j: JobRequirements) -> RuleResult | None:
    if not j.required_degrees:
        return None
    if c.degree is None:
        return _verify("degree", None, j.required_degrees, "Candidate degree unknown.",
                       j, "required_degrees")
    if any(_norm(d) in _norm(c.degree) or _norm(c.degree) in _norm(d) for d in j.required_degrees):
        return _ok("degree", c.degree, j.required_degrees, "Degree requirement met.",
                   j, "required_degrees")
    return _conflict(j, "required_degrees", rule="degree", candidate_value=c.degree,
                     requirement=j.required_degrees, reason="Degree does not match requirement.")


def duration(c: Candidate, j: JobRequirements) -> RuleResult | None:
    if j.duration_months is None or c.available_months is None:
        return None
    if c.available_months >= j.duration_months:
        return _ok("duration", c.available_months, j.duration_months,
                   "Availability covers duration.", j, "duration_months")
    return _conflict(j, "duration_months", rule="duration", candidate_value=c.available_months,
                     requirement=j.duration_months,
                     reason="Candidate availability shorter than internship duration.")


def mandatory_skills(c: Candidate, j: JobRequirements) -> RuleResult | None:
    """Missing mandatory skills -> NEEDS_VERIFICATION, never INELIGIBLE: a profile is an
    incomplete record of what a person can do (principle 4). Optional skills are ignored."""
    if not j.required_skills:
        return None
    have = {_norm(s) for s in c.skills}
    need = {_norm(s) for s in j.required_skills}
    missing = sorted(need - have)
    if not missing:
        return _ok("mandatory_skills", sorted(have & need), sorted(need),
                   "All mandatory skills present.", j, "required_skills")
    return _verify("mandatory_skills", sorted(have), sorted(need),
                   f"Mandatory skills not on profile: {', '.join(missing)}.", j, "required_skills")


RULES = (graduation_year, country, remote_policy, experience, degree, duration, mandatory_skills)


def evaluate(candidate: Candidate, job: JobRequirements) -> EligibilityDecision:
    results = [r for rule in RULES if (r := rule(candidate, job)) is not None]
    if any(r.decision == Status.INELIGIBLE for r in results):
        status = Status.INELIGIBLE
    elif any(r.decision == Status.NEEDS_VERIFICATION for r in results):
        status = Status.NEEDS_VERIFICATION
    else:
        status = Status.ELIGIBLE
    return EligibilityDecision(status=status, results=results)
