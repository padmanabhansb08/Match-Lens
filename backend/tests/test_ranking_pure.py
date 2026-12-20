from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from app.ranking import features as F
from app.ranking.config import RankingConfig, Weights
from app.ranking.zero_match import Funnel, ZeroMatch, classify


def test_weights_must_sum_to_one_and_be_nonnegative():
    assert RankingConfig().weights.technical == 0.30
    with pytest.raises(ValueError):
        Weights(technical=0.5)
    with pytest.raises(ValueError):
        Weights(technical=0.40, project=0.20, interest=0.20, work_preference=0.15, location=0.15,
                freshness=-0.10)


def test_technical_coverage_and_unknown():
    assert F.technical({"python", "sql"}, {"python", "sql"}, set()) == 1.0
    assert F.technical({"python"}, {"python", "sql"}, set()) == 0.5
    assert F.technical({"python"}, {"python"}, {"docker"}) == pytest.approx(0.8)
    assert F.technical({"python"}, set(), set()) is None            # unknown, NOT zero


def test_similarity_mapping_clips():
    assert F.similarity_to_unit(0.9, 0.15, 0.65) == 1.0
    assert F.similarity_to_unit(0.0, 0.15, 0.65) == 0.0
    assert F.similarity_to_unit(0.40, 0.15, 0.65) == pytest.approx(0.5)


def test_semantic_fit_unknown_without_vectors():
    v = np.array([1.0, 0.0], dtype=np.float32)
    assert F.semantic_fit(None, v, 0.1, 0.6) is None
    assert F.semantic_fit(v, v, 0.1, 0.6) == 1.0


def test_work_preference_matrix_and_unknown():
    assert F.work_preference("remote", "onsite") == 0.0
    assert F.work_preference("remote", "remote") == 1.0
    assert F.work_preference("any", None) is None
    assert F.work_preference(None, "remote") is None


def test_location_rules():
    assert F.location(["Bengaluru"], True, "Bengaluru", "IN", "hybrid", "Bengaluru") == 1.0
    assert F.location(["IN"], True, "Pune", "IN", "onsite", "Pune") == 0.6
    assert F.location(["Bengaluru"], True, "Berlin", "DE", None, "Berlin") == 0.0
    assert F.location(["Bengaluru"], True, None, None, None, None) is None
    assert F.location(["Bengaluru"], False, None, None, "remote", "Remote") == 0.0
    assert F.location(["Bengaluru"], True, None, None, "remote", "Remote") == 1.0


def test_freshness_halves_every_half_life():
    now = datetime(2026, 12, 20, tzinfo=UTC)
    assert F.freshness(now, now, 60) == pytest.approx(1.0)
    assert F.freshness(now - timedelta(days=60), now, 60) == pytest.approx(0.5)
    assert F.freshness(None, now, 60) is None


def test_missing_data_never_raises_score():
    w = Weights()
    full, cov_full, _ = F.combine({"technical": 0.5, "project": 0.5, "interest": 0.5,
                                   "work_preference": 0.5, "location": 0.5, "freshness": 0.5}, w)
    part, cov_part, _ = F.combine({"technical": 0.5, "project": None, "interest": 0.5,
                                   "work_preference": 0.5, "location": 0.5, "freshness": 0.5}, w)
    assert part < full and cov_part == pytest.approx(cov_full - 0.20)
    assert full == pytest.approx(0.5) and cov_full == pytest.approx(1.0)


# ---- zero-match classification -------------------------------------------------
def funnel(**kw):
    base = dict(corpus_total=150, corpus_active=140, retrieved=50)
    base.update(kw)
    return Funnel(**base)


@pytest.mark.parametrize("kw,expected", [
    (dict(recommended=3), ZeroMatch.NOT_ZERO),
    (dict(retrieval_error="timeout", recommended=0), ZeroMatch.RETRIEVAL_FAILURE),
    (dict(retrieval_error="timeout", recommended=3), ZeroMatch.RETRIEVAL_FAILURE),   # failures win
    (dict(corpus_total=0, corpus_active=0, retrieved=0), ZeroMatch.DATA_SOURCE_FAILURE),
    (dict(corpus_active=0, retrieved=0), ZeroMatch.STALE_DATA),
    (dict(newest_job_age_days=200.0), ZeroMatch.STALE_DATA),
    (dict(corpus_active=5, retrieved=5), ZeroMatch.INSUFFICIENT_COVERAGE),
    (dict(ineligible=50), ZeroMatch.NO_ELIGIBLE_JOBS),
    (dict(ineligible=40, needs_verification=10), ZeroMatch.INSUFFICIENT_INFORMATION),
    (dict(ineligible=20, below_threshold=30), ZeroMatch.NO_RELEVANT_JOBS),
    (dict(retrieved=0), ZeroMatch.NO_RELEVANT_JOBS),
    (dict(ineligible=10, needs_verification=5, below_threshold=35), ZeroMatch.NO_RELEVANT_JOBS),
])
def test_zero_match_classification(kw, expected):
    assert classify(funnel(**kw)) == expected


def test_restrictive_preferences_flag():
    assert classify(funnel(retrieved=0), hard_prefs_excluded_all=True) == ZeroMatch.PREFERENCES_TOO_RESTRICTIVE


def test_every_eligible_job_removed_by_preferences_is_preferences_too_restrictive():
    f = funnel(retrieved=30, ineligible=10, eligible_before_prefs=20, preference_excluded=20)
    assert classify(f) == ZeroMatch.PREFERENCES_TOO_RESTRICTIVE
    # a partial exclusion is not "too restrictive": the rest fell below the threshold
    assert classify(funnel(retrieved=30, ineligible=10, eligible_before_prefs=20, preference_excluded=5,
                           below_threshold=15)) == ZeroMatch.NO_RELEVANT_JOBS
