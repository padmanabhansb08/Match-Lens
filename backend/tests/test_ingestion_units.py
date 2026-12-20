from decimal import Decimal

from app.extraction import rules
from app.ingestion import normalize as nz


def test_clean_text_strips_html_and_normalises():
    raw = "<div>Hello&nbsp;<b>World</b></div><script>x()</script><p>Line  two\u200b</p>"
    out = nz.clean_text(raw)
    assert "x()" not in out and "<" not in out
    assert "Hello" in out and "Line two" in out


def test_company_normalisation():
    assert nz.normalize_company("Harbor Analytics Pvt. Ltd.") == "harbor analytics"
    assert nz.normalize_company("ACME, Inc") == nz.normalize_company("acme inc.")


def test_location_unknown_stays_unknown():
    assert nz.normalize_location("Bangalore, KA") == ("Bengaluru", "IN")
    assert nz.normalize_location("Somewhere Odd") == ("Somewhere Odd", None)
    assert nz.normalize_location(None) == (None, None)


def test_canonical_url_drops_tracking_and_rejects_bad_schemes():
    a = nz.canonical_url("https://www.Example.com/jobs/1/?utm_source=x&id=2")
    assert a == "https://example.com/jobs/1?id=2"
    assert nz.canonical_url("javascript:alert(1)") is None
    assert nz.canonical_url("") is None


def test_grad_year_range_and_list():
    f = rules.grad_years("Graduating batches 2026 to 2028 only.")
    assert f.value == [2026, 2027, 2028] and "2026" in f.evidence
    assert rules.grad_years("Open to students graduating in 2028 or 2029.").value == [2028, 2029]
    assert rules.grad_years("Build things.") is None


def test_up_to_compensation_is_not_fixed():
    assert rules.fixed_compensation("Earn up to ₹90,000 per month.") is None
    assert rules.fixed_compensation("Stipend of ₹30,000 per month.").value == {
        "amount": Decimal("30000"), "currency": "INR", "period": "month"}


def test_remote_contradiction_has_low_confidence():
    f = rules.remote_policy("This is a fully remote role.\nAll staff must work on-site daily.")
    assert f.confidence < 0.6


def test_remote_exceptional():
    f = rules.remote_policy("Remote work is possible only as an exception.")
    assert f.value == "remote_exceptional"


def test_skills_sections_required_vs_preferred_and_ignored_elsewhere():
    t = "About the role\nWe love Rust and Python.\nRequirements:\nPython\nDocker\nNice to have: Kubernetes"
    req, pref = rules.skills(t)
    assert set(req) == {"python", "docker"} and set(pref) == {"kubernetes"}


def test_no_experience_phrase():
    assert rules.min_experience("No prior experience is required.").value == 0.0
    assert rules.min_experience("Needs 3 years of professional experience.").value == 3.0
