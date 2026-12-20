"""Pipeline behaviour on the test DB with the TEST-ONLY hashing embedder (no semantics: these tests
check control flow and invariants, not relevance quality)."""
from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.eligibility.engine import Candidate
from app.embeddings.indexer import index_jobs
from app.embeddings.service import CachedEmbedder, HashingEmbedder
from app.ingestion.importer import import_jobs
from app.ranking import pipeline
from app.ranking.config import RankingConfig
from app.ranking.pipeline import RankingProfile
from app.ranking.zero_match import ZeroMatch

URL = "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens_test"
try:
    engine = create_engine(URL)
    with engine.connect() as c:
        ok = c.execute(text("select 1 from information_schema.columns where table_name='job_embeddings' "
                            "and column_name='content_hash'")).scalar() is not None
except Exception:  # noqa: BLE001
    ok = False
pytestmark = pytest.mark.skipif(not ok, reason="test DB missing/not migrated")
NOW = datetime(2026, 12, 20, tzinfo=UTC)
PUB = "2026-12-01T00:00:00+00:00"


def job(i, company, title, extra="", skills="Python"):
    return {"external_id": f"j{i}", "company": company, "title": title, "published_at": PUB,
            "location": "Bengaluru, India",
            "description": f"About the role\nBuild AI assistants with python and retrieval.\n{extra}\n\n"
                           f"Requirements:\n{skills}"}


def make_session(records, pad_extra=""):
    conn = engine.connect()
    tx = conn.begin()
    sess = Session(bind=conn, join_transaction_mode="create_savepoint")
    import_jobs(sess, source_name="t", kind="json", records=records, synthetic=True, now=NOW)
    # pad the corpus so INSUFFICIENT_COVERAGE (<20 active) does not mask what we test
    import_jobs(sess, source_name="t", kind="json", now=NOW, records=[
        {"external_id": f"pad{i}", "company": f"Pad{i}", "title": "Filler Intern", "published_at": PUB,
         "description": f"Unrelated filler role number {i} about accounting ledgers. {pad_extra}"}
        for i in range(25)])
    emb = CachedEmbedder(HashingEmbedder())
    index_jobs(sess, emb.inner, "t")
    return conn, tx, sess, emb


@pytest.fixture
def env(request):
    records, pad_extra = request.param if isinstance(request.param, tuple) else (request.param, "")
    conn, tx, sess, emb = make_session(records, pad_extra)
    yield sess, emb
    sess.close()
    tx.rollback()
    conn.close()


def prof(**kw):
    c = dict(graduation_year=2029, country="IN", skills={"python"})
    c.update(kw.pop("cand", {}))
    return RankingProfile(candidate=Candidate(**c), interest_text="AI assistants with python and retrieval",
                          preferred_locations=["Bengaluru"], work_style="any", **kw)


Q = "ai assistants python retrieval"
RECS = [job(1, "A", "AI Intern", "Only students graduating in 2027 are eligible."),
        job(2, "B", "AI Engineer Intern", "Open to students graduating in 2029."),
        job(3, "C", "AI Research Intern", "Remote work is possible only as an exception.")]


@pytest.mark.parametrize("env", [RECS], indirect=True)
def test_ineligible_never_recommended_even_when_most_similar(env):
    s, emb = env
    r = pipeline.recommend(s, emb, prof(), Q, "t", RankingConfig(threshold=0.0), NOW)
    ids = [x.job_id for x in r.recommended]
    assert "j1" not in ids and "j2" in ids
    assert [e for e, _ in r.excluded_ineligible] == ["j1"]
    assert r.excluded_ineligible[0][1].results[0].rule == "graduation_year"


@pytest.mark.parametrize("env", [RECS], indirect=True)
def test_verification_queue_is_separate(env):
    s, emb = env
    r = pipeline.recommend(s, emb, prof(cand={"remote_only": True}), Q, "t",
                           RankingConfig(threshold=0.0), NOW)
    assert "j3" in [x.job_id for x in r.verification] and "j3" not in [x.job_id for x in r.recommended]
    assert r.funnel.needs_verification >= 1


@pytest.mark.parametrize("env", [RECS], indirect=True)
def test_dismissed_job_is_excluded_and_counted(env):
    s, emb = env
    r = pipeline.recommend(s, emb, prof(dismissed_job_ids={"j2"}), Q, "t", RankingConfig(threshold=0.0), NOW)
    assert "j2" not in [x.job_id for x in r.recommended] and r.funnel.dismissed == 1


@pytest.mark.parametrize("env", [RECS], indirect=True)
def test_reproducible(env):
    s, emb = env
    cfg = RankingConfig(threshold=0.0)
    a = pipeline.recommend(s, emb, prof(), Q, "t", cfg, NOW)
    b = pipeline.recommend(s, emb, prof(), Q, "t", cfg, NOW)
    assert [(x.job_id, x.score) for x in a.recommended] == [(x.job_id, x.score) for x in b.recommended]


@pytest.mark.parametrize("env", [RECS], indirect=True)
def test_score_components_are_visible_and_sum(env):
    s, emb = env
    r = pipeline.recommend(s, emb, prof(), Q, "t", RankingConfig(threshold=0.0), NOW)
    top = r.recommended[0]
    assert set(top.contributions) == {"technical", "project", "interest", "work_preference", "location",
                                      "freshness"}
    assert sum(top.contributions.values()) == pytest.approx(top.score)
    assert top.features["project"] is None           # profile has no projects -> unknown, contributes 0
    assert top.coverage == pytest.approx(0.8)


@pytest.mark.parametrize("env", [[job(i, "SameCo", f"AI Intern {i}", "Open to students graduating in 2029.")
                                  for i in range(5)]], indirect=True)
def test_company_diversity_cap(env):
    s, emb = env
    r = pipeline.recommend(s, emb, prof(), Q, "t", RankingConfig(threshold=0.0, max_per_company=2), NOW)
    same = [x for x in r.recommended if x.job_id.startswith("j")]
    assert len(same) == 2 and r.funnel.diversity_suppressed == 3


BAD = "Only students graduating in 2027 are eligible."


@pytest.mark.parametrize("env", [([job(i, f"Co{i}", "AI Intern", BAD) for i in range(4)], BAD)],
                         indirect=True)
def test_all_ineligible_is_no_eligible_jobs_with_adaptive_overfetch(env):
    s, emb = env
    r = pipeline.recommend(s, emb, prof(), Q, "t",
                           RankingConfig(threshold=0.0, retrieval_depth=2, min_eligible_pool=3,
                                         max_retrieval_depth=16), NOW)
    assert r.recommended == [] and r.zero_match == ZeroMatch.NO_ELIGIBLE_JOBS
    assert r.funnel.retrieval_depth_used > 2                     # it widened the pool


@pytest.mark.parametrize("env", [RECS], indirect=True)
def test_high_threshold_means_no_relevant_jobs_not_failure(env):
    s, emb = env
    r = pipeline.recommend(s, emb, prof(), Q, "t", RankingConfig(threshold=0.99), NOW)
    assert r.recommended == [] and r.zero_match == ZeroMatch.NO_RELEVANT_JOBS
    assert r.funnel.below_threshold >= 1


@pytest.mark.parametrize("env", [RECS], indirect=True)
def test_retrieval_failure_is_not_reported_as_empty_result(env, monkeypatch):
    s, emb = env

    def boom(*a, **k):
        raise TimeoutError("vector store timed out")
    monkeypatch.setattr(pipeline.search, "hybrid_search", boom)
    r = pipeline.recommend(s, emb, prof(), Q, "t", RankingConfig(), NOW)
    assert r.zero_match == ZeroMatch.RETRIEVAL_FAILURE and "timed out" in r.funnel.retrieval_error
    assert r.recommended == []


# ---------------- preference memory integration ----------------
from app.memory.engine import say  # noqa: E402


def mem(*statements):
    prefs = []
    for st in statements:
        prefs, _ = say(prefs, st, NOW)
    return prefs


def pjob(i, company, title, desc, location="Bengaluru, India"):
    return {"external_id": f"p{i}", "company": company, "title": title, "published_at": PUB, "location": location,
            "description": f"About the role\n{desc}\n\nRequirements:\nPython"}


PREF_JOBS = [
    pjob(1, "A", "AI Engineering Intern",
         "Build LLM assistants and retrieval pipelines. This is an on-site role in our office."),
    pjob(2, "B", "Frontend Engineering Intern",
         "Build accessible interfaces with React components. This is an on-site role in our office."),
    pjob(3, "C", "AI Engineering Intern", "Build LLM assistants and retrieval pipelines. This is a fully remote role.",
         location="Remote"),
]


@pytest.mark.parametrize("env", [PREF_JOBS], indirect=True)
def test_hard_preference_exclusion_and_exception(env):
    s, emb = env
    cfg = RankingConfig(threshold=0.0, max_per_company=99)
    only_remote = mem("I only want remote internships.")
    r = pipeline.recommend(s, emb, prof(), Q, "t", cfg, NOW, memory=only_remote)
    ids = {x.job_id for x in r.recommended}
    assert "p3" in ids and "p1" not in ids and "p2" not in ids
    assert {e for e, _ in r.excluded_by_preferences} >= {"p1", "p2"} and r.funnel.preference_excluded >= 2

    with_exc = mem("I only want remote internships.", "Actually, Bengaluru is fine for AI roles.")
    r2 = pipeline.recommend(s, emb, prof(), Q, "t", cfg, NOW, memory=with_exc)
    ids2 = {x.job_id for x in r2.recommended}
    assert "p1" in ids2 and "p2" not in ids2                       # AI in Bengaluru allowed; frontend still not

    forgot = mem("I only want remote internships.", "Bengaluru is fine for AI roles.",
                 "Forget the Bengaluru exception.")
    r3 = pipeline.recommend(s, emb, prof(), Q, "t", cfg, NOW, memory=forgot)
    assert "p1" not in {x.job_id for x in r3.recommended}          # forgotten preference no longer affects results


@pytest.mark.parametrize("env", [PREF_JOBS[:2]], indirect=True)
def test_unknown_work_mode_goes_to_verification_under_a_hard_preference(env):
    s, emb = env
    r = pipeline.recommend(s, emb, prof(), Q, "t", RankingConfig(threshold=0.0), NOW,
                           memory=mem("I only want remote internships."))
    pads = [x for x in r.recommended if x.job_id.startswith("pad")]
    assert r.funnel.preference_excluded >= 2
    # pad jobs state no work mode -> VERIFY (unknown), never silently included or excluded
    assert not pads and any(x.job_id.startswith("pad") for x in r.verification)
