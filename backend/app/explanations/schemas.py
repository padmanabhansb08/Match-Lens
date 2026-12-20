"""Typed explanation structure. Every factual claim names the evidence it rests on; nothing is trusted
until `validator.validate` has re-checked it against the stored job text and the candidate profile."""
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

Section = Literal["why_matches", "strengths", "requirements", "missing", "uncertain", "conflicts"]
Status = Literal["SUPPORTED", "UNSUPPORTED", "UNKNOWN"]
Level = Literal["mandatory", "preferred", "info"]


class CandidateEvidence(BaseModel):
    field: str
    value: Any


class JobEvidence(BaseModel):
    source_doc_id: str
    excerpt: str
    start: int            # char offset into the job document text; -1 => structured field, see `field`
    end: int
    field: str | None = None
    level: Level = "info"
    extraction_confidence: float | None = None


class Claim(BaseModel):
    id: str
    section: Section
    text: str
    candidate_evidence: CandidateEvidence | None = None
    job_evidence: JobEvidence | None = None
    absent_field: str | None = None      # "the posting does not state <field>" (verified as absence)
    status: Status = "SUPPORTED"
    note: str | None = None


class Explanation(BaseModel):
    job_id: str
    method: Literal["template", "llm"]
    claims: list[Claim] = Field(default_factory=list)
    rejected: list[Claim] = Field(default_factory=list)
    fallback_reason: str | None = None
    disclaimer: str = ("Relevance scores rank fit to your profile; they are not hiring probabilities.")


@dataclass
class SkillRef:
    name: str
    required: bool
    evidence_line: str | None


@dataclass
class JobDoc:
    doc_id: str                       # e.g. "job:v2-0012@<content_hash8>"
    title: str
    text: str                         # title + "\n" + cleaned description (what is embedded / quoted)
    fields: dict[str, Any]            # allowed_graduation_years, eligible_countries, remote_policy, ...
    skills: list[SkillRef] = field(default_factory=list)
    field_evidence: dict[str, dict] = field(default_factory=dict)


@dataclass
class ProfileFacts:
    graduation_year: int | None = None
    country: str | None = None
    remote_only: bool = False
    experience_years: float | None = None
    skills: set[str] = field(default_factory=set)
    interest_text: str | None = None
    projects_text: str | None = None
    work_style: str | None = None
    preferred_locations: list[str] = field(default_factory=list)

    def get(self, name: str) -> Any:
        v = getattr(self, name, None)
        return sorted(v) if isinstance(v, set) else v


@dataclass
class ScoreInfo:
    score: float
    coverage: float
    features: dict[str, float | None]
    contributions: dict[str, float]
