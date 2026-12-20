"""pgvector + hybrid search against the test DB, using the TEST-ONLY hashing embedder (no semantics)."""
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.embeddings.indexer import index_jobs
from app.embeddings.service import CachedEmbedder, HashingEmbedder
from app.ingestion.importer import import_jobs
from app.models.tables import JobEmbedding
from app.retrieval.search import fts_search, hybrid_search, semantic_search

URL = "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens_test"
try:
    engine = create_engine(URL)
    with engine.connect() as c:
        ok = c.execute(text("select 1 from information_schema.columns where table_name='job_embeddings' "
                            "and column_name='content_hash'")).scalar() is not None
except Exception:  # noqa: BLE001
    ok = False
pytestmark = pytest.mark.skipif(not ok, reason="test DB missing/not migrated")

DOCS = [
    {"external_id": "1", "company": "A", "title": "Backend Intern", "description": "python api database service"},
    {"external_id": "2", "company": "B", "title": "Frontend Intern", "description": "react typescript interface"},
    {"external_id": "3", "company": "C", "title": "Data Intern", "description": "pandas dashboards python analysis"},
]


@pytest.fixture
def s():
    conn = engine.connect()
    tx = conn.begin()
    sess = Session(bind=conn, join_transaction_mode="create_savepoint")
    import_jobs(sess, source_name="t", kind="json", records=DOCS, synthetic=True)
    yield sess
    sess.close()
    tx.rollback()
    conn.close()


def test_index_is_idempotent_and_detects_staleness(s):
    emb = HashingEmbedder()
    a = index_jobs(s, emb, "t")
    b = index_jobs(s, emb, "t")
    assert (a.embedded, b.embedded, b.skipped) == (3, 0, 3)
    import_jobs(s, source_name="t", kind="json", records=[{**DOCS[0], "description": "rust kernel drivers"}])
    c = index_jobs(s, emb, "t")
    assert (c.refreshed, c.skipped) == (1, 2)
    assert s.query(JobEmbedding).count() == 3


def test_semantic_search_orders_by_cosine_and_scopes_to_source(s):
    emb = CachedEmbedder(HashingEmbedder())
    index_jobs(s, emb.inner, "t")
    res = semantic_search(s, emb, "react typescript interface", "t", k=3)
    # indexed text is "title\ndescription", so the match is strong but not a perfect 1.0
    assert res[0][0] == "2" and res[0][1] > res[1][1] and 0.5 < res[0][1] < 1.0
    assert [r[1] for r in res] == sorted((r[1] for r in res), reverse=True)
    assert semantic_search(s, emb, "react", "other-source", k=3) == []


def test_hybrid_contains_union_and_is_deterministic(s):
    emb = CachedEmbedder(HashingEmbedder())
    index_jobs(s, emb.inner, "t")
    q = "python dashboards"
    h1 = hybrid_search(s, emb, q, "t", k=3)
    assert h1 == hybrid_search(s, emb, q, "t", k=3)
    assert set(h1) <= {"1", "2", "3"} and "3" in h1[:2]
    assert fts_search(s, "", "t") == []
