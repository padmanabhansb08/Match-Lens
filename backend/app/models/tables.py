"""Core schema. Structured fields are real columns; JSONB only for flexible payloads
(evidence maps, feature breakdowns, experiment configs)."""
from datetime import date, datetime
from decimal import Decimal

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, ts_col, utcnow

EMBED_DIM = 384  # all-MiniLM-L6-v2


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)  # separates seeded from real
    created_at: Mapped[datetime] = ts_col()


class UserSession(Base):
    """Server-side session. Only the SHA-256 of the bearer token is stored, never the token."""
    __tablename__ = "user_sessions"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = ts_col()
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class CandidateProfile(Base):
    __tablename__ = "candidate_profiles"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    graduation_year: Mapped[int | None] = mapped_column(Integer)
    country: Mapped[str | None] = mapped_column(String(2))
    degree: Mapped[str | None] = mapped_column(String(120))
    experience_years: Mapped[float | None] = mapped_column(Float)
    available_months: Mapped[int | None] = mapped_column(Integer)
    work_authorization: Mapped[list[str]] = mapped_column(ARRAY(String(2)), default=list)
    summary: Mapped[str | None] = mapped_column(Text)
    interest_text: Mapped[str | None] = mapped_column(Text)        # free-text goals (career-interest feature)
    remote_only: Mapped[bool] = mapped_column(Boolean, default=False)
    open_to_remote: Mapped[bool] = mapped_column(Boolean, default=True)
    work_style: Mapped[str | None] = mapped_column(String(8))      # remote | hybrid | onsite | any
    preferred_locations: Mapped[list[str]] = mapped_column(ARRAY(String(80)), default=list)
    embedding = mapped_column(Vector(EMBED_DIM), nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[datetime] = ts_col(onupdate=utcnow)


class ProfileVersion(Base):
    __tablename__ = "profile_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    profile_id: Mapped[int] = mapped_column(ForeignKey("candidate_profiles.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer)
    snapshot: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = ts_col()
    __table_args__ = (UniqueConstraint("profile_id", "version"),)


class Skill(Base):
    __tablename__ = "skills"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)  # canonical, lower-case


class CandidateSkill(Base):
    __tablename__ = "candidate_skills"
    profile_id: Mapped[int] = mapped_column(
        ForeignKey("candidate_profiles.id", ondelete="CASCADE"), primary_key=True)
    skill_id: Mapped[int] = mapped_column(ForeignKey("skills.id"), primary_key=True)
    source: Mapped[str] = mapped_column(String(16), default="user")  # user | resume_inferred
    confirmed: Mapped[bool] = mapped_column(Boolean, default=True)


class CandidateProject(Base):
    __tablename__ = "candidate_projects"
    id: Mapped[int] = mapped_column(primary_key=True)
    profile_id: Mapped[int] = mapped_column(ForeignKey("candidate_profiles.id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(16), default="user")
    confirmed: Mapped[bool] = mapped_column(Boolean, default=True)


class Preference(Base):
    """One row per current preference; every change appends to preference_versions."""
    __tablename__ = "preferences"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    category: Mapped[str] = mapped_column(String(40))  # location, remote, role, industry, ...
    value: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(16), default="prefer")  # require|prefer|avoid|exclude|exception
    conditions: Mapped[dict] = mapped_column(JSONB, default=dict)  # `when` clause: all must hold
    version: Mapped[int] = mapped_column(Integer, default=1)
    scope: Mapped[str | None] = mapped_column(String(200))  # e.g. "role=ai"
    priority: Mapped[int] = mapped_column(Integer, default=2)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    source_statement: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(16), default="user")  # user|chat|feedback|resume
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = ts_col()
    updated_at: Mapped[datetime] = ts_col(onupdate=utcnow)
    __table_args__ = (
        CheckConstraint("kind in ('require','prefer','avoid','exclude','exception')", name="kind_valid"),
        CheckConstraint("confidence between 0 and 1", name="confidence_range"),
    )


class PreferenceVersion(Base):
    __tablename__ = "preference_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    preference_id: Mapped[int] = mapped_column(
        ForeignKey("preferences.id", ondelete="CASCADE"), index=True)
    previous_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("preference_versions.id", ondelete="SET NULL"))
    snapshot: Mapped[dict] = mapped_column(JSONB)          # state AFTER this change
    before: Mapped[dict | None] = mapped_column(JSONB)     # state BEFORE (None = row was created)
    change_set_id: Mapped[str | None] = mapped_column(String(36), index=True)
    op: Mapped[str | None] = mapped_column(String(24))
    change_reason: Mapped[str | None] = mapped_column(Text)
    undone_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = ts_col()


class Company(Base):
    __tablename__ = "companies"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    normalized_name: Mapped[str] = mapped_column(String(200), unique=True)
    official_domain: Mapped[str | None] = mapped_column(String(253))


class JobSource(Base):
    __tablename__ = "job_sources"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    kind: Mapped[str] = mapped_column(String(24))  # csv|json|manual|url|ats|synthetic
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("job_sources.id"))
    external_id: Mapped[str | None] = mapped_column(String(200))
    company_id: Mapped[int] = mapped_column(ForeignKey("companies.id"), index=True)
    title: Mapped[str] = mapped_column(String(300))
    original_description: Mapped[str] = mapped_column(Text)
    cleaned_description: Mapped[str] = mapped_column(Text)
    source_url: Mapped[str | None] = mapped_column(Text)
    application_url: Mapped[str | None] = mapped_column(Text)
    canonical_url: Mapped[str | None] = mapped_column(Text)
    location: Mapped[str | None] = mapped_column(String(200))
    country: Mapped[str | None] = mapped_column(String(2))
    remote_policy: Mapped[str | None] = mapped_column(String(24))
    employment_type: Mapped[str | None] = mapped_column(String(24))
    min_experience_years: Mapped[float | None] = mapped_column(Float)
    allowed_graduation_years: Mapped[list[int] | None] = mapped_column(ARRAY(Integer))
    eligible_countries: Mapped[list[str] | None] = mapped_column(ARRAY(String(2)))
    required_degrees: Mapped[list[str] | None] = mapped_column(ARRAY(String(80)))
    duration_months: Mapped[int | None] = mapped_column(Integer)
    start_date: Mapped[date | None] = mapped_column(Date)
    fixed_compensation: Mapped[Decimal | None] = mapped_column(Numeric(12, 2))  # never "up to"
    compensation_period: Mapped[str | None] = mapped_column(String(12))
    currency: Mapped[str | None] = mapped_column(String(3))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    extraction_confidence: Mapped[float | None] = mapped_column(Float)
    # field -> {value, evidence, confidence, method, verified}; unknown fields are absent
    field_evidence: Mapped[dict] = mapped_column(JSONB, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    content_hash: Mapped[str] = mapped_column(String(64))
    duplicate_of_id: Mapped[int | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = ts_col()
    updated_at: Mapped[datetime] = ts_col(onupdate=utcnow)
    # Weighted FTS: title (A) outranks description (B).
    search_vector = mapped_column(TSVECTOR, Computed(
        "setweight(to_tsvector('english', coalesce(title,'')), 'A') || "
        "setweight(to_tsvector('english', coalesce(cleaned_description,'')), 'B')",
        persisted=True))
    skills = relationship("JobSkill", cascade="all, delete-orphan")
    __table_args__ = (
        UniqueConstraint("source_id", "external_id"),
        Index("ix_jobs_search_vector", "search_vector", postgresql_using="gin"),
        Index("ix_jobs_active_expires", "is_active", "expires_at"),
        Index("ix_jobs_content_hash", "content_hash"),
        Index("ix_jobs_canonical_url", "canonical_url"),
        CheckConstraint("remote_policy is null or remote_policy in "
                        "('remote','hybrid','onsite','remote_exceptional')", name="remote_valid"),
    )


class JobVersion(Base):
    __tablename__ = "job_versions"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))
    snapshot: Mapped[dict] = mapped_column(JSONB)
    change_summary: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = ts_col()
    __table_args__ = (UniqueConstraint("job_id", "version"),)


class JobSkill(Base):
    __tablename__ = "job_skills"
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    skill_id: Mapped[int] = mapped_column(ForeignKey("skills.id"), primary_key=True)
    required: Mapped[bool] = mapped_column(Boolean, default=True)  # False = preferred
    evidence: Mapped[str | None] = mapped_column(Text)


class JobEmbedding(Base):
    __tablename__ = "job_embeddings"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    section: Mapped[str] = mapped_column(String(24))  # full|responsibilities|requirements
    content_hash: Mapped[str] = mapped_column(String(64))  # job content the vector was computed from
    model_name: Mapped[str] = mapped_column(String(120))
    model_version: Mapped[str] = mapped_column(String(40))
    embedding = mapped_column(Vector(EMBED_DIM))
    created_at: Mapped[datetime] = ts_col()
    __table_args__ = (UniqueConstraint("job_id", "section", "model_name", "model_version"),)


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("job_sources.id"))
    status: Mapped[str] = mapped_column(String(24), default="running")
    started_at: Mapped[datetime] = ts_col()
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created: Mapped[int] = mapped_column(Integer, default=0)
    updated: Mapped[int] = mapped_column(Integer, default=0)
    unchanged: Mapped[int] = mapped_column(Integer, default=0)
    rejected: Mapped[int] = mapped_column(Integer, default=0)
    errors: Mapped[list | None] = mapped_column(JSONB)


class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = ts_col()


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(12))
    content: Mapped[str] = mapped_column(Text)
    tool_calls: Mapped[list | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = ts_col()


class RecommendationRun(Base):
    __tablename__ = "recommendation_runs"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    config: Mapped[dict] = mapped_column(JSONB)  # weights, k, thresholds, retrieval method
    funnel: Mapped[dict] = mapped_column(JSONB)  # counts for zero-match diagnostics
    zero_match_category: Mapped[str | None] = mapped_column(String(32))
    latency_ms: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = ts_col()


class Recommendation(Base):
    __tablename__ = "recommendations"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("recommendation_runs.id", ondelete="CASCADE"), index=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    rank: Mapped[int | None] = mapped_column(Integer)
    queue: Mapped[str] = mapped_column(String(16))  # recommended | verification
    score: Mapped[float | None] = mapped_column(Float)
    features: Mapped[dict] = mapped_column(JSONB)  # per-feature contribution
    __table_args__ = (UniqueConstraint("run_id", "job_id"),
                      CheckConstraint("queue in ('recommended','verification')",
                                      name="queue_valid"))


class EligibilityDecisionRow(Base):
    __tablename__ = "eligibility_decisions"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("recommendation_runs.id", ondelete="CASCADE"), index=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    status: Mapped[str] = mapped_column(String(24))
    rule_results: Mapped[list] = mapped_column(JSONB)
    rule_version: Mapped[str] = mapped_column(String(16))
    __table_args__ = (UniqueConstraint("run_id", "job_id"),)


class Feedback(Base):
    __tablename__ = "feedback"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    job_id: Mapped[int | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    action: Mapped[str] = mapped_column(String(32))
    scope: Mapped[str] = mapped_column(String(16), default="item")  # item|temporary; permanent = a confirmed preference
    comment: Mapped[str | None] = mapped_column(Text)
    is_test_data: Mapped[bool] = mapped_column(Boolean, default=False)   # set server-side from users.is_demo
    undone_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = ts_col()
    recommendation_id: Mapped[int | None] = mapped_column(
        ForeignKey("recommendations.id", ondelete="SET NULL"))
    classification: Mapped[str] = mapped_column(String(24), default="other")   # see app/feedback/policy.py
    detail: Mapped[dict] = mapped_column(JSONB, default=dict)      # derived at write time: families, city, reason
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))   # temporary dismissals
    consent_share: Mapped[bool] = mapped_column(Boolean, default=False)  # user agrees to an anonymised test case
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resolution_note: Mapped[str | None] = mapped_column(Text)


class SavedJob(Base):
    __tablename__ = "saved_jobs"
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True)
    created_at: Mapped[datetime] = ts_col()


class EvaluationDataset(Base):
    __tablename__ = "evaluation_datasets"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    version: Mapped[str] = mapped_column(String(24))
    split: Mapped[str] = mapped_column(String(8))  # dev | val | test
    __table_args__ = (UniqueConstraint("name", "version", "split"),
                      CheckConstraint("split in ('dev','val','test')", name="split_valid"))


class EvaluationLabel(Base):
    __tablename__ = "evaluation_labels"
    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("evaluation_datasets.id", ondelete="CASCADE"), index=True)
    profile_key: Mapped[str] = mapped_column(String(80))  # fictional profile id
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    relevance: Mapped[int] = mapped_column(Integer)
    eligibility: Mapped[str | None] = mapped_column(String(24))
    label_source: Mapped[str] = mapped_column(String(16))  # synthetic|derived|ai_assisted|human
    annotator: Mapped[str | None] = mapped_column(String(80))
    __table_args__ = (
        UniqueConstraint("dataset_id", "profile_key", "job_id", "label_source"),
        CheckConstraint("relevance between 0 and 3", name="relevance_range"),
        CheckConstraint("label_source in ('synthetic','derived','ai_assisted','human')",
                        name="label_source_valid"),
    )


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = ts_col()
    git_commit: Mapped[str | None] = mapped_column(String(40))
    dataset_id: Mapped[int | None] = mapped_column(ForeignKey("evaluation_datasets.id"))
    config: Mapped[dict] = mapped_column(JSONB)
    environment: Mapped[dict] = mapped_column(JSONB)
    metrics: Mapped[dict | None] = mapped_column(JSONB)  # absent metric == unavailable
    runtime_seconds: Mapped[float | None] = mapped_column(Float)
    errors: Mapped[list | None] = mapped_column(JSONB)


class BackgroundTask(Base):
    __tablename__ = "background_tasks"
    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(40))
    status: Mapped[str] = mapped_column(String(16), default="queued")
    idempotency_key: Mapped[str | None] = mapped_column(String(120), unique=True)
    payload: Mapped[dict] = mapped_column(JSONB, default=dict)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = ts_col()
    updated_at: Mapped[datetime] = ts_col(onupdate=utcnow)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    action: Mapped[str] = mapped_column(String(60))
    detail: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = ts_col()
