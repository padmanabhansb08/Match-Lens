import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------- auth ----------------
class Credentials(Strict):
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)

    @field_validator("email")
    @classmethod
    def _lower(cls, v: str) -> str:
        return v.lower()


class LoginIn(Strict):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def _lower(cls, v: str) -> str:
        return v.lower()


class UserOut(BaseModel):
    id: int
    email: str
    is_admin: bool
    is_demo: bool


class AuthOut(BaseModel):
    user: UserOut
    token: str                      # also set as an HttpOnly cookie; API clients may use `Authorization: Bearer`
    expires_at: datetime


# ---------------- profile ----------------
class ProjectIn(Strict):
    title: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)


class ProfileIn(Strict):
    graduation_year: int | None = Field(default=None, ge=1990, le=2100)
    country: str | None = Field(default=None, pattern=r"^[A-Za-z]{2}$")
    degree: str | None = Field(default=None, max_length=120)
    experience_years: float | None = Field(default=None, ge=0, le=50)
    available_months: int | None = Field(default=None, ge=1, le=60)
    work_authorization: list[str] | None = Field(default=None, max_length=20)
    summary: str | None = Field(default=None, max_length=2000)
    interest_text: str | None = Field(default=None, max_length=1500)
    skills: list[str] | None = Field(default=None, max_length=100)
    projects: list[ProjectIn] | None = Field(default=None, max_length=10)
    preferred_locations: list[str] | None = Field(default=None, max_length=10)
    work_style: Literal["remote", "hybrid", "onsite", "any"] | None = None
    open_to_remote: bool | None = None
    remote_only: bool | None = None

    @field_validator("skills", "preferred_locations")
    @classmethod
    def _clean_list(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        out = []
        for x in v:
            x = re.sub(r"\s+", " ", x).strip()
            if not x or len(x) > 80:
                raise ValueError("entries must be 1-80 characters")
            if x.lower() not in {o.lower() for o in out}:
                out.append(x)
        return out

    @field_validator("work_authorization")
    @classmethod
    def _codes(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return v
        if any(not re.fullmatch(r"[A-Za-z]{2}", c) for c in v):
            raise ValueError("use 2-letter country codes")
        return [c.upper() for c in v]

    @field_validator("country")
    @classmethod
    def _cc(cls, v: str | None) -> str | None:
        return v.upper() if v else v


# ---------------- preferences ----------------
class StatementIn(Strict):
    statement: str = Field(min_length=1, max_length=600)
    expected_head: int | None = None


class ConfirmIn(Strict):
    clause: str = Field(min_length=1, max_length=600)
    intent: dict[str, Any]


# ---------------- recommendations ----------------
class GenerateIn(Strict):
    query: str | None = Field(default=None, max_length=1000)
    top_n: int = Field(default=10, ge=1, le=25)
    source: str | None = Field(default=None, max_length=80)
    use_memory: bool = True


class CompareIn(Strict):
    recommendation_ids: list[int] = Field(min_length=2, max_length=3)


# ---------------- account ----------------
class DeleteAccountIn(Strict):
    password: str = Field(min_length=1, max_length=128)
    confirm: Literal["DELETE"]


class ImportIn(Strict):
    source_name: str = Field(min_length=1, max_length=80)
    kind: Literal["json", "csv", "manual", "synthetic"] = "json"
    synthetic: bool = False
    records: list[dict[str, Any]] = Field(min_length=1)


# ---------------- feedback ----------------
FeedbackAction = Literal["save", "dismiss", "interested", "not_interested", "incorrect_recommendation",
                         "incorrect_eligibility", "incorrect_explanation", "already_applied", "expired_job",
                         "duplicate_listing", "wrong_location", "wrong_technology", "wrong_experience_level", "other"]


class FeedbackReason(Strict):
    value: str = Field(min_length=1, max_length=80)


class FeedbackIn(Strict):
    recommendation_id: int | None = None
    job_id: int | None = None
    action: FeedbackAction
    comment: str | None = Field(default=None, max_length=500)
    scope: Literal["item", "temporary"] = "item"       # permanent changes only via a confirmed preference
    temporary_days: int | None = Field(default=None, ge=1, le=90)
    reason: FeedbackReason | None = None
    consent_share: bool = False


class ResolveIn(Strict):
    note: str = Field(min_length=1, max_length=500)
