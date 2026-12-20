"""Pure feature functions. Each returns a float in [0, 1] or None when the input is unknown.

Missing-data policy (DECISIONS D24): an unknown feature contributes 0 to the score (a lower bound),
never a neutral/average value, so missing information can never *raise* a score. `coverage` reports
what share of the total weight was backed by known data, so callers can see how much of a score is
evidence and how much is absence.
"""
import math
from collections.abc import Mapping, Sequence
from datetime import datetime

import numpy as np

from app.ranking.config import Weights

PolicyMatrix = {  # candidate preferred work style -> job remote_policy -> fit
    "remote": {"remote": 1.0, "remote_exceptional": 0.3, "hybrid": 0.3, "onsite": 0.0},
    "hybrid": {"hybrid": 1.0, "remote": 0.7, "remote_exceptional": 0.5, "onsite": 0.3},
    "onsite": {"onsite": 1.0, "hybrid": 0.6, "remote_exceptional": 0.4, "remote": 0.2},
    "any": {"remote": 1.0, "hybrid": 1.0, "onsite": 1.0, "remote_exceptional": 1.0},
}


def technical(cand_skills: set[str], required: set[str], preferred: set[str]) -> float | None:
    cs = {s.lower() for s in cand_skills}
    req, pref = {s.lower() for s in required}, {s.lower() for s in preferred}
    cov_r = len(cs & req) / len(req) if req else None
    cov_p = len(cs & pref) / len(pref) if pref else None
    if cov_r is None and cov_p is None:
        return None
    if cov_r is None:
        return cov_p
    return cov_r if cov_p is None else 0.8 * cov_r + 0.2 * cov_p


def similarity_to_unit(cos: float, lo: float, hi: float) -> float:
    """Linear map of cosine similarity into [0,1] with clipping. lo/hi are uncalibrated defaults."""
    return min(1.0, max(0.0, (cos - lo) / (hi - lo)))


def semantic_fit(profile_vec: np.ndarray | None, job_vec: np.ndarray | None, lo: float, hi: float
                 ) -> float | None:
    if profile_vec is None or job_vec is None:
        return None
    return similarity_to_unit(float(np.dot(profile_vec, job_vec)), lo, hi)  # vectors are L2-normalised


def work_preference(style: str | None, job_policy: str | None) -> float | None:
    if style is None or job_policy is None:
        return None
    return PolicyMatrix[style].get(job_policy)


def location(preferred: Sequence[str], open_to_remote: bool, job_city: str | None,
             job_country: str | None, job_policy: str | None, job_location_raw: str | None) -> float | None:
    if (job_location_raw or "").strip().lower() == "remote" or job_policy == "remote":
        return 1.0 if open_to_remote else 0.0
    if not job_city and not job_country:
        return None
    pref = {p.lower() for p in preferred}
    if not pref:
        return None
    if job_city and job_city.lower() in pref:
        return 1.0
    if job_country and job_country.lower() in pref:
        return 0.6
    return 0.0


def freshness(published_at: datetime | None, now: datetime, half_life_days: float) -> float | None:
    if published_at is None:
        return None
    age = max((now - published_at).total_seconds() / 86400, 0.0)
    return math.exp(-math.log(2) * age / half_life_days)


def combine(values: Mapping[str, float | None], weights: Weights) -> tuple[float, float, dict[str, float]]:
    """Return (score, coverage, per-feature contribution). Unknown -> contributes 0."""
    w = weights.model_dump()
    contrib = {k: (w[k] * v if v is not None else 0.0) for k, v in values.items()}
    coverage = sum(w[k] for k, v in values.items() if v is not None)
    return sum(contrib.values()), coverage, contrib
