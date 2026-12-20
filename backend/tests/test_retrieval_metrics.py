import math

import pytest

from app.evaluations.metrics import (
    hit_rate_at_k,
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.retrieval.bm25 import BM25
from app.retrieval.rrf import rrf_fuse


def test_rrf_worked_example():
    out = dict(rrf_fuse({"kw": ["a", "b", "c"], "sem": ["b", "c", "d"]}, k=60))
    assert out["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert out["a"] == pytest.approx(1 / 61)
    assert out["d"] == pytest.approx(1 / 63)
    assert [d for d, _ in rrf_fuse({"kw": ["a", "b", "c"], "sem": ["b", "c", "d"]})][0] == "b"


def test_rrf_dedupes_and_is_deterministic():
    a = rrf_fuse({"x": ["a", "a", "b"], "y": ["b"]})
    assert dict(a)["a"] == pytest.approx(1 / 61)
    assert rrf_fuse({"x": ["z", "y"]}) == rrf_fuse({"x": ["z", "y"]})


def test_rrf_k_changes_ordering():
    # a and c are #1 in one list each; b is #2 in both. Small k rewards top ranks, large k
    # rewards agreement.
    r = {"x": ["a", "b"], "y": ["c", "b"]}
    assert rrf_fuse(r, k=0)[0][0] == "a"   # a=1, c=1, b=1 -> tie, broken by id
    assert rrf_fuse(r, k=60)[0][0] == "b"  # b=2/62 beats 1/61


def test_precision_recall_hit_mrr():
    rel = {"a": 3, "b": 0, "c": 2, "d": 1, "e": 2}
    ranked = ["b", "a", "x", "c"]
    assert precision_at_k(ranked, rel, 4) == 0.5
    assert recall_at_k(ranked, rel, 4) == pytest.approx(2 / 3)
    assert hit_rate_at_k(ranked, rel, 1) == 0.0
    assert reciprocal_rank(ranked, rel) == 0.5
    assert recall_at_k(["a"], {"a": 0}, 1) is None


def test_ndcg():
    rel = {"a": 3, "b": 2}
    assert ndcg_at_k(["a", "b"], rel, 2) == pytest.approx(1.0)
    worse = ndcg_at_k(["b", "a"], rel, 2)
    ideal = 7 + 3 / math.log2(3)
    assert worse == pytest.approx((3 + 7 / math.log2(3)) / ideal)
    assert ndcg_at_k(["a"], {}, 5) is None


def test_mean_ignores_unavailable():
    assert mean([1.0, None, 0.0]) == 0.5 and mean([None]) is None


def test_bm25_ranks_term_match_first():
    idx = BM25({"1": "python backend internship", "2": "frontend react internship",
                "3": "agent memory tool calling python"})
    assert idx.search("react")[0][0] == "2"
    assert idx.search("nonexistentterm") == []
