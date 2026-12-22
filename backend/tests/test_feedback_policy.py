from datetime import UTC, datetime, timedelta

import pytest

from app.feedback import policy as P
from app.memory.model import JobAttrs, Pref

NOW = datetime(2026, 12, 20, tzinfo=UTC)


def rej(job, action="not_interested", fams=("frontend",), reason=None, age=1):
    d = {"families": list(fams), "city": None, "skills": []}
    if reason:
        d["reason"] = reason
    return (job, action, d, NOW - timedelta(days=age))


def test_every_action_has_a_spec_and_only_expected_ones_dismiss():
    assert set(P.SPECS) == set(P.ACTIONS) and len(P.ACTIONS) == 14
    assert {a for a, s in P.SPECS.items() if not s.dismisses} == {
        "save", "interested", "incorrect_eligibility", "incorrect_explanation", "other"}
    assert P.SPECS["incorrect_eligibility"].classification == "eligibility_failure"
    assert P.SPECS["incorrect_explanation"].classification == "explanation_failure"


def test_one_rejection_never_suggests_anything():
    assert P.suggest([rej(1)], [], NOW) == []


def test_three_distinct_rejections_suggest_a_soft_avoid_not_an_exclusion():
    s = P.suggest([rej(1), rej(2), rej(3)], [], NOW)
    assert len(s) == 1 and s[0].evidence_count == 3
    assert s[0].intent["kind"] == "avoid" and s[0].intent["value"] == "frontend"     # soft, reversible
    assert "unless you confirm" in s[0].reason


def test_repeating_the_same_job_does_not_count_three_times():
    assert P.suggest([rej(1), rej(1), rej(1)], [], NOW) == []


def test_old_rejections_are_outside_the_window():
    assert P.suggest([rej(1, age=40), rej(2, age=41), rej(3, age=2)], [], NOW) == []


def test_already_covered_or_contradicting_preferences_suppress_suggestions():
    for pref in (Pref(kind="avoid", category="role_family", value="frontend"),
                 Pref(kind="exclude", category="role_family", value="frontend"),
                 Pref(kind="prefer", category="role_family", value="frontend")):   # user said they want it
        assert P.suggest([rej(1), rej(2), rej(3)], [pref], NOW) == []


def test_generic_families_are_never_suggested():
    assert P.derive_detail("dismiss", JobAttrs(families=["general"]), None)["families"] == []


def test_non_drift_actions_do_not_count():
    assert P.suggest([rej(i, "already_applied") for i in range(5)], [], NOW) == []
    assert P.suggest([rej(i, "expired_job") for i in range(5)], [], NOW) == []


def test_location_and_skill_thresholds_are_two():
    loc = [rej(i, "wrong_location", fams=(), reason={"category": "location", "value": "Pune"}) for i in (1, 2)]
    sk = [rej(i, "wrong_technology", fams=(), reason={"category": "skill", "value": "java"}) for i in (3, 4)]
    got = {(x.intent["category"], x.intent["value"]) for x in P.suggest(loc + sk, [], NOW)}
    assert got == {("location", "Pune"), ("skill", "java")}


def test_suggestions_are_capped_and_ordered_by_evidence():
    r = [rej(i, fams=("ai",)) for i in range(5)] + [rej(10 + i, fams=("data",)) for i in range(3)] + \
        [rej(20 + i, fams=("mobile",)) for i in range(3)] + [rej(30 + i, fams=("backend",)) for i in range(3)]
    s = P.suggest(r, [], NOW)
    assert len(s) == 3 and s[0].intent["value"] == "ai"


def test_reason_validation():
    attrs = JobAttrs(city="Pune", skills=["java", "sql"], families=["backend"])
    assert P.derive_detail("wrong_location", attrs, None)["reason"] == {"category": "location", "value": "Pune"}
    assert P.derive_detail("wrong_technology", attrs, {"value": "Java"})["reason"]["value"] == "java"
    with pytest.raises(P.FeedbackError):
        P.derive_detail("wrong_technology", attrs, None)
    with pytest.raises(P.FeedbackError):
        P.derive_detail("wrong_technology", attrs, {"value": "rust"})          # not in the posting
    with pytest.raises(P.FeedbackError):
        P.derive_detail("wrong_location", JobAttrs(), None)


def test_temporary_scope_expiry():
    assert P.expiry("item", None, NOW) is None
    assert P.expiry("temporary", None, NOW) == NOW + timedelta(days=14)
    assert P.expiry("temporary", 3, NOW) == NOW + timedelta(days=3)
