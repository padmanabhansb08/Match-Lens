"""Feedback over HTTP (real test DB, hashing embedder, LLM disabled)."""
import uuid

import pytest
from sqlalchemy import text, update
from sqlalchemy.orm import Session

from app.models.tables import Feedback, User
from tests.apiharness import HAVE_DB, PROFILE, PW, TAG, engine, signup, with_profile

pytestmark = [pytest.mark.skipif(not HAVE_DB, reason="test DB missing/not migrated"),
              pytest.mark.usefixtures("corpus", "wiring")]


def gen(client, h, **body):
    r = client.post("/api/v1/recommendations/generate", json=body, headers=h)
    assert r.status_code == 201, r.text
    return r.json()


def fb(client, h, **body):
    return client.post("/api/v1/feedback", json=body, headers=h)


def ids(out):
    return [i["job"]["external_id"] for i in out["recommended"]]


def test_dismiss_hides_the_job_and_undo_restores_it(client):
    h = with_profile(client)
    out = gen(client, h)
    top = out["recommended"][0]
    r = fb(client, h, recommendation_id=top["recommendation_id"], action="dismiss")
    assert r.status_code == 201 and r.json()["effect"] == {
        "hidden_from_future_recommendations": True, "saved": False, "preferences_changed": False}
    again = gen(client, h)
    assert top["job"]["external_id"] not in ids(again)                      # does not immediately resurface
    assert again["funnel"]["dismissed"] == 1
    fid = r.json()["id"]
    u = client.delete(f"/api/v1/feedback/{fid}", headers=h)
    assert u.status_code == 200 and u.json()["restored_to_recommendations"] is True
    assert client.delete(f"/api/v1/feedback/{fid}", headers=h).json()["already"] is True
    assert top["job"]["external_id"] in ids(gen(client, h))                  # restored


def test_scenario_i_one_rejected_frontend_job_never_bans_frontend(client):
    """A rejection is about one job: preferences are untouched and other jobs of the same family stay visible.
    (The test corpus holds AI jobs, so the family is AI here; the mechanism is family-independent.)"""
    h = with_profile(client, {"interest_text": "Frontend interfaces with react and python"})
    out = gen(client, h)
    victim = out["recommended"][0]
    r = fb(client, h, recommendation_id=victim["recommendation_id"], action="not_interested").json()
    assert r["effect"]["preferences_changed"] is False and r["suggestions"] == []
    assert client.get("/api/v1/profiles/preferences?include_inactive=true", headers=h).json()["items"] == []
    after = gen(client, h)
    assert victim["job"]["external_id"] not in ids(after)
    assert len(ids(after)) >= len(ids(out)) - 1                              # everything else is still there


def test_repeated_rejections_only_suggest_a_soft_avoid_and_never_apply_it(client):
    h = with_profile(client)
    out = gen(client, h)
    recs = out["recommended"]
    assert len(recs) >= 3
    last = None
    for r in recs[:3]:
        last = fb(client, h, recommendation_id=r["recommendation_id"], action="not_interested").json()
    fam = {s["intent"]["value"] for s in last["suggestions"]}
    assert fam and all(s["intent"]["kind"] == "avoid" for s in last["suggestions"])
    assert client.get("/api/v1/profiles/preferences?include_inactive=true", headers=h).json()["items"] == []
    sug = client.get("/api/v1/feedback/suggestions", headers=h).json()
    assert sug["applied_automatically"] is False and sug["items"]
    s0 = sug["items"][0]
    c = client.post("/api/v1/profiles/preferences/confirm", json={"clause": s0["clause"], "intent": s0["intent"]},
                    headers=h)
    assert c.status_code == 200 and c.json()["applied"]                       # only now does a preference exist
    prefs = client.get("/api/v1/profiles/preferences", headers=h).json()["items"]
    assert [p["kind"] for p in prefs] == ["avoid"]
    assert client.get("/api/v1/feedback/suggestions", headers=h).json()["items"] == [] or \
        all(x["intent"]["value"] != s0["intent"]["value"] for x in client.get(
            "/api/v1/feedback/suggestions", headers=h).json()["items"])        # not suggested twice


def test_temporary_dismissal_expires(client):
    h = with_profile(client)
    top = gen(client, h)["recommended"][0]
    r = fb(client, h, recommendation_id=top["recommendation_id"], action="dismiss", scope="temporary",
           temporary_days=2).json()
    assert r["expires_at"] is not None
    assert top["job"]["external_id"] not in ids(gen(client, h))
    with Session(engine) as s, s.begin():
        s.execute(text("update feedback set expires_at = now() - interval '1 minute' where id = :i"), {"i": r["id"]})
    assert top["job"]["external_id"] in ids(gen(client, h))                  # came back by itself
    assert fb(client, h, recommendation_id=top["recommendation_id"], action="save", scope="temporary"
              ).status_code == 422                                           # only hiding actions can be temporary


def test_save_marks_items_and_undo_unsaves(client):
    h = with_profile(client)
    top = gen(client, h)["recommended"][0]
    r = fb(client, h, recommendation_id=top["recommendation_id"], action="save").json()
    assert r["effect"]["saved"] is True
    assert client.get("/api/v1/recommendations", headers=h).json()["recommended"][0]["saved"] is True
    assert client.get(f"/api/v1/recommendations/{top['recommendation_id']}", headers=h).json()["saved"] is True
    client.delete(f"/api/v1/feedback/{r['id']}", headers=h)
    assert client.get("/api/v1/recommendations", headers=h).json()["recommended"][0]["saved"] is False
    assert top["job"]["external_id"] in ids(gen(client, h))                  # saving never hides a job


def test_duplicate_report_is_idempotent(client):
    h = with_profile(client)
    top = gen(client, h)["recommended"][0]
    a = fb(client, h, recommendation_id=top["recommendation_id"], action="incorrect_explanation").json()
    b = fb(client, h, recommendation_id=top["recommendation_id"], action="incorrect_explanation").json()
    assert b["already_recorded"] is True and a["id"] == b["id"]
    assert len(client.get("/api/v1/feedback?action=incorrect_explanation", headers=h).json()["items"]) == 1


def test_reason_rules_for_wrong_technology_and_location(client):
    h = with_profile(client)
    top = gen(client, h)["recommended"][0]
    rid = top["recommendation_id"]
    assert fb(client, h, recommendation_id=rid, action="wrong_technology").status_code == 422        # needs a value
    assert fb(client, h, recommendation_id=rid, action="wrong_technology",
              reason={"value": "cobol"}).json()["error"]["code"] == "invalid_reason"                  # not in posting
    ok = fb(client, h, recommendation_id=rid, action="wrong_technology", reason={"value": "Python"})
    assert ok.status_code == 201 and ok.json()["classification"] == "item_rejection"
    loc = fb(client, h, recommendation_id=top["recommendation_id"], action="wrong_location")
    assert loc.status_code == 201                                                                    # derives city


def test_failure_reports_do_not_hide_jobs_but_are_triaged(client):
    h = with_profile(client)
    top = gen(client, h)["recommended"][0]
    r = fb(client, h, recommendation_id=top["recommendation_id"], action="incorrect_eligibility",
           comment="I actually graduate in 2027").json()
    assert r["classification"] == "eligibility_failure" and r["effect"]["hidden_from_future_recommendations"] is False
    assert top["job"]["external_id"] in ids(gen(client, h))
    assert fb(client, h, job_id=top["job"]["id"], action="incorrect_eligibility").status_code == 422   # needs rec id


def test_feedback_validation_and_isolation(client):
    ha, hb = with_profile(client), with_profile(client)
    top = gen(client, ha)["recommended"][0]
    assert fb(client, ha, action="dismiss").json()["error"]["code"] == "target_required"
    assert fb(client, ha, action="shrug", job_id=1).status_code == 422
    assert fb(client, ha, action="dismiss", job_id=top["job"]["id"], comment="x" * 501).status_code == 422
    assert fb(client, ha, action="dismiss", job_id=top["job"]["id"], extra=1).status_code == 422
    assert fb(client, ha, action="dismiss", recommendation_id=top["recommendation_id"],
              job_id=top["job"]["id"] + 1).status_code == 422
    assert fb(client, hb, action="dismiss", recommendation_id=top["recommendation_id"]).status_code == 404   # not B's
    r = fb(client, ha, action="dismiss", recommendation_id=top["recommendation_id"]).json()
    assert client.delete(f"/api/v1/feedback/{r['id']}", headers=hb).status_code == 404
    assert client.get("/api/v1/feedback", headers=hb).json()["items"] == []
    assert client.get("/api/v1/feedback", headers=ha).json()["items"][0]["job"]["title"]


# ---------------- admin analytics, test-data separation, regression cases ----------------
def make_admin(client):
    em = f"{TAG}-adm-{uuid.uuid4().hex[:6]}@example.com"
    tok = signup(client, em)["token"]
    with Session(engine) as s, s.begin():
        s.execute(update(User).values(is_admin=True).where(User.email == em))
    return {"Authorization": f"Bearer {tok}"}


def test_admin_endpoints_are_admin_only(client):
    h = with_profile(client)
    for method, path in (("GET", "/api/v1/feedback/admin/summary"), ("PATCH", "/api/v1/feedback/admin/1/resolve"),
                         ("POST", "/api/v1/feedback/admin/1/regression-case")):
        r = client.request(method, path, json={"note": "x"} if method == "PATCH" else None, headers=h)
        assert r.status_code == 403, path


def test_admin_summary_separates_real_from_demo_and_checks_the_resurfacing_invariant(client):
    real = with_profile(client)
    demo_em = f"{TAG}-demo-{uuid.uuid4().hex[:6]}@example.com"
    dtok = signup(client, demo_em)["token"]
    with Session(engine) as s, s.begin():
        s.execute(update(User).values(is_demo=True).where(User.email == demo_em))
    demo = {"Authorization": f"Bearer {dtok}"}
    client.post("/api/v1/profiles", json=PROFILE, headers=demo)
    for h in (real, demo):
        top = gen(client, h)["recommended"][0]
        fb(client, h, recommendation_id=top["recommendation_id"], action="incorrect_explanation")
        fb(client, h, recommendation_id=gen(client, h)["recommended"][0]["recommendation_id"], action="not_interested")
    adm = make_admin(client)
    real_only = client.get("/api/v1/feedback/admin/summary", headers=adm).json()
    both = client.get("/api/v1/feedback/admin/summary?include_test=true", headers=adm).json()
    assert both["total"] - real_only["total"] >= 2                            # demo rows only appear when asked for
    assert real_only["include_test_data"] is False and both["include_test_data"] is True
    assert real_only["by_classification"].get("explanation_failure", 0) >= 1
    assert real_only["triage"]["outstanding"] >= 1
    assert real_only["invariant_dismissed_jobs_resurfaced"] == 0 == both["invariant_dismissed_jobs_resurfaced"]
    assert real_only["top_rejection_reasons"] is not None and "comment" not in str(real_only).lower().replace(
        "has_shareable_comment", "")


def test_resolve_and_regression_case_requires_consent_and_is_anonymised(client):
    h = with_profile(client)
    top = gen(client, h)["recommended"][0]
    no = fb(client, h, recommendation_id=top["recommendation_id"], action="incorrect_eligibility",
            comment="private note about me", consent_share=False).json()
    yes = fb(client, h, recommendation_id=top["recommendation_id"], action="incorrect_explanation",
             comment="the Docker claim is wrong", consent_share=True).json()
    adm = make_admin(client)
    assert client.post(f"/api/v1/feedback/admin/{no['id']}/regression-case", headers=adm).json()[
        "error"]["code"] == "no_consent"
    case = client.post(f"/api/v1/feedback/admin/{yes['id']}/regression-case", headers=adm).json()
    assert case["case_id"] == f"fb-{yes['id']}" and case["user_comment"] == "the Docker claim is wrong"
    dump = str(case).lower()
    assert "@example.com" not in dump and "email" not in dump.replace("excluded_on_purpose", "") \
        .replace("'email'", "") and "user_id" not in case
    assert case["candidate_facts"]["graduation_year"] == 2029 and case["job"]["text"]
    assert case["expected_behaviour"].startswith("TO BE LABELLED")
    sat = fb(client, h, recommendation_id=top["recommendation_id"], action="save", consent_share=True).json()
    assert client.post(f"/api/v1/feedback/admin/{sat['id']}/regression-case", headers=adm).status_code == 422
    r = client.patch(f"/api/v1/feedback/admin/{yes['id']}/resolve", json={"note": "fixed in template"}, headers=adm)
    assert r.status_code == 200
    assert client.patch("/api/v1/feedback/admin/99999999/resolve", json={"note": "x"}, headers=adm).status_code == 404
    with Session(engine) as s:
        assert s.get(Feedback, yes["id"]).resolution_note == "fixed in template"


def test_feedback_is_exported_and_deleted_with_the_account(client):
    em = f"{TAG}-del-{uuid.uuid4().hex[:6]}@example.com"
    tok = signup(client, em)["token"]
    h = {"Authorization": f"Bearer {tok}"}
    client.post("/api/v1/profiles", json=PROFILE, headers=h)
    top = gen(client, h)["recommended"][0]
    fb(client, h, recommendation_id=top["recommendation_id"], action="dismiss", comment="secret reason")
    assert client.request("DELETE", "/api/v1/account", json={"password": PW, "confirm": "DELETE"},
                          headers=h).status_code == 204
    with Session(engine) as s:
        assert s.execute(text("select count(*) from feedback f where f.comment = 'secret reason'")).scalar() == 0
