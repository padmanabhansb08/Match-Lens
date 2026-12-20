import pytest

from app.eligibility.engine import Candidate, JobRequirements, Status, evaluate


def cand(**kw):
    base = dict(graduation_year=2029, country="IN", skills={"python", "fastapi"})
    base.update(kw)
    return Candidate(**base)


def rule(decision, name):
    return next(r for r in decision.results if r.rule == name)


def test_graduation_year_conflict_is_ineligible_despite_skill_match():
    d = evaluate(cand(), JobRequirements(allowed_graduation_years=[2026, 2027],
                                         required_skills={"python"}))
    assert d.status == Status.INELIGIBLE
    r = rule(d, "graduation_year")
    assert r.candidate_value == 2029 and r.requirement == [2026, 2027] and r.reason


def test_graduation_year_ok():
    d = evaluate(cand(), JobRequirements(allowed_graduation_years=[2026, 2029, 2030]))
    assert d.status == Status.ELIGIBLE


def test_missing_job_restriction_is_not_a_rejection():
    d = evaluate(cand(), JobRequirements())
    assert d.status == Status.ELIGIBLE and d.results == []


def test_unknown_candidate_year_needs_verification_not_ineligible():
    d = evaluate(cand(graduation_year=None), JobRequirements(allowed_graduation_years=[2027]))
    assert d.status == Status.NEEDS_VERIFICATION


def test_india_vs_us_only_remote():
    d = evaluate(cand(), JobRequirements(eligible_countries=["US"], remote_policy="remote"))
    assert d.status == Status.INELIGIBLE
    assert rule(d, "country").decision == Status.INELIGIBLE


def test_work_authorization_overrides_residence():
    d = evaluate(cand(work_authorization={"US"}), JobRequirements(eligible_countries=["us"]))
    assert d.status == Status.ELIGIBLE


@pytest.mark.parametrize("policy,expected", [
    ("remote", Status.ELIGIBLE), ("remote_exceptional", Status.NEEDS_VERIFICATION),
    ("onsite", Status.INELIGIBLE), ("hybrid", Status.INELIGIBLE), (None, Status.NEEDS_VERIFICATION),
])
def test_remote_only_candidate(policy, expected):
    d = evaluate(cand(remote_only=True), JobRequirements(remote_policy=policy))
    assert d.status == expected


def test_non_remote_candidate_ignores_policy():
    assert evaluate(cand(), JobRequirements(remote_policy="onsite")).status == Status.ELIGIBLE


def test_optional_skill_missing_does_not_reject():
    d = evaluate(cand(), JobRequirements(preferred_skills={"docker"}))
    assert d.status == Status.ELIGIBLE


def test_missing_mandatory_skill_is_verification_not_rejection():
    d = evaluate(cand(), JobRequirements(required_skills={"Docker"}))
    assert d.status == Status.NEEDS_VERIFICATION


def test_mandatory_skill_case_insensitive():
    d = evaluate(cand(skills={"Python"}), JobRequirements(required_skills={"python"}))
    assert d.status == Status.ELIGIBLE


def test_experience():
    j = JobRequirements(min_experience_years=3)
    assert evaluate(cand(experience_years=0), j).status == Status.INELIGIBLE
    assert evaluate(cand(experience_years=3), j).status == Status.ELIGIBLE
    assert evaluate(cand(), j).status == Status.NEEDS_VERIFICATION


def test_low_confidence_conflict_downgrades_to_verification():
    j = JobRequirements(allowed_graduation_years=[2027],
                        confidence={"allowed_graduation_years": 0.3})
    assert evaluate(cand(), j).status == Status.NEEDS_VERIFICATION


def test_ineligible_beats_verification():
    j = JobRequirements(allowed_graduation_years=[2027], required_skills={"docker"})
    assert evaluate(cand(), j).status == Status.INELIGIBLE


def test_duration_and_degree():
    j = JobRequirements(duration_months=6, required_degrees=["B.E."])
    assert evaluate(cand(available_months=3, degree="B.E. CSE"), j).status == Status.INELIGIBLE
    assert evaluate(cand(available_months=6, degree="B.E. CSE"), j).status == Status.ELIGIBLE
    assert evaluate(cand(available_months=6, degree="MBA"), j).status == Status.INELIGIBLE


def test_deterministic():
    j = JobRequirements(allowed_graduation_years=[2029], required_skills={"docker"})
    assert evaluate(cand(), j) == evaluate(cand(), j)


def test_evidence_propagates():
    j = JobRequirements(allowed_graduation_years=[2027],
                        evidence={"allowed_graduation_years": "Graduating batch of 2027 only"})
    assert rule(evaluate(cand(), j), "graduation_year").evidence == "Graduating batch of 2027 only"


def test_low_confidence_extraction_cannot_clear_a_job():
    """Regression: contradictory remote text extracted as 'remote' @0.4 used to return ELIGIBLE."""
    j = JobRequirements(remote_policy="remote", confidence={"remote_policy": 0.4})
    d = evaluate(cand(remote_only=True), j)
    assert d.status == Status.NEEDS_VERIFICATION
    assert "too low" in rule(d, "remote_policy").reason
