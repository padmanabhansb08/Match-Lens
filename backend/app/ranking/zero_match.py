"""Classify why a recommendation list is empty (or needs a warning). Pure and exhaustively testable.

Order matters: system failures are checked BEFORE content outcomes, so a broken retriever is never
reported as a legitimate "nothing suitable" result.
"""
from dataclasses import dataclass
from enum import StrEnum


class ZeroMatch(StrEnum):
    NOT_ZERO = "NOT_ZERO"
    DATA_SOURCE_FAILURE = "DATA_SOURCE_FAILURE"
    RETRIEVAL_FAILURE = "RETRIEVAL_FAILURE"
    INSUFFICIENT_COVERAGE = "INSUFFICIENT_COVERAGE"
    STALE_DATA = "STALE_DATA"
    NO_ELIGIBLE_JOBS = "NO_ELIGIBLE_JOBS"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    NO_RELEVANT_JOBS = "NO_RELEVANT_JOBS"
    PREFERENCES_TOO_RESTRICTIVE = "PREFERENCES_TOO_RESTRICTIVE"


@dataclass
class Funnel:
    """Corpus-level counts (whole database) vs pool-level counts (retrieved candidates)."""
    corpus_total: int = 0
    corpus_active: int = 0              # active, non-duplicate
    corpus_expired: int = 0
    corpus_duplicates: int = 0
    retrieved: int = 0                  # candidates entering eligibility
    retrieval_depth_used: int = 0
    ineligible: int = 0
    needs_verification: int = 0
    dismissed: int = 0
    preference_excluded: int = 0        # removed by the user's hard preferences (after eligibility)
    eligible_before_prefs: int = 0
    below_threshold: int = 0
    diversity_suppressed: int = 0
    recommended: int = 0
    retrieval_error: str | None = None
    newest_job_age_days: float | None = None


def classify(f: Funnel, min_corpus: int = 20, stale_after_days: float = 90.0,
             hard_prefs_excluded_all: bool = False) -> ZeroMatch:
    if f.retrieval_error:
        return ZeroMatch.RETRIEVAL_FAILURE
    if f.corpus_total == 0:
        return ZeroMatch.DATA_SOURCE_FAILURE
    if f.corpus_active == 0:
        return ZeroMatch.STALE_DATA
    if f.recommended > 0:
        return ZeroMatch.NOT_ZERO
    if f.newest_job_age_days is not None and f.newest_job_age_days > stale_after_days:
        return ZeroMatch.STALE_DATA
    if f.corpus_active < min_corpus:
        return ZeroMatch.INSUFFICIENT_COVERAGE
    if hard_prefs_excluded_all or (f.eligible_before_prefs > 0 and f.preference_excluded == f.eligible_before_prefs):
        return ZeroMatch.PREFERENCES_TOO_RESTRICTIVE
    if f.retrieved == 0:
        return ZeroMatch.NO_RELEVANT_JOBS
    if f.ineligible == f.retrieved:
        return ZeroMatch.NO_ELIGIBLE_JOBS
    if f.needs_verification > 0 and f.below_threshold == 0:
        return ZeroMatch.INSUFFICIENT_INFORMATION
    return ZeroMatch.NO_RELEVANT_JOBS
