import pytest

from app.evaluations.runner import latency_summary, percentile, score_rankings


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 99) == 5
    assert percentile([], 50) is None
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


def test_latency_summary_keys():
    s = latency_summary([10.0, 20.0, 30.0])
    assert s["p50_ms"] == 20.0 and s["n"] == 3.0


REL = {"q1": {"a": 3, "b": 0, "c": 2}, "q2": {"x": 0, "y": 0}, "q3": {"m": 2, "n": 1}}


def test_score_rankings_hand_computed():
    r = {"q1": ["b", "a", "c"], "q2": ["x", "y"], "q3": ["m"]}
    out = score_rankings(r, REL, {"q1": {"b"}})
    assert out["n_queries"] == 3 and out["n_queries_without_relevant"] == 1
    assert out["results_for_unanswerable"] == 2              # q2 returned 2 results, none valid
    assert out["precision@5"] == pytest.approx((2 / 5 + 1 / 5) / 2)   # q1 and q3 only
    assert out["recall@5"] == pytest.approx((1.0 + 1.0) / 2)
    assert out["mrr"] == pytest.approx((1 / 2 + 1.0) / 2)
    assert out["hit_rate@5"] == 1.0
    assert out["coverage"] == 1.0
    assert out["ineligible_rate@5"] == pytest.approx((1 / 5 + 0 + 0) / 3)


def test_empty_results_reduce_coverage():
    out = score_rankings({"q1": [], "q3": ["m"]}, REL)
    assert out["coverage"] == 0.5 and out["precision@1"] == 0.5


def test_all_unanswerable_gives_unavailable_metrics():
    out = score_rankings({"q2": ["x"]}, REL)
    assert out["precision@5"] is None and out["ndcg@10"] is None and out["mrr"] is None
