"""Aggregate ranking metrics over many queries, plus latency percentiles.

Conventions (also documented in BENCHMARKS.md):
* A query with NO relevant judged item cannot be scored for recall/MRR/NDCG/hit-rate, so it is
  excluded from those means and counted in `n_queries_without_relevant`. Precision@k is also
  computed only over queries that have a relevant item, so the zero-match profile does not
  silently drag the mean; its raw behaviour is reported via `results_for_unanswerable`.
* `coverage` = fraction of ALL queries that returned at least one result.
* `ineligible_rate_at_k` = share of the top-k results labelled INELIGIBLE for that profile
  (a retrieval-only system has no eligibility filter; this quantifies why one is needed).
"""
import math
from collections.abc import Mapping, Sequence

from app.evaluations import metrics as m

KS_P = (1, 5, 10)
KS_R = (5, 10)
KS_N = (5, 10)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def latency_summary(samples_ms: Sequence[float]) -> dict[str, float | None]:
    return {"n": float(len(samples_ms)), "p50_ms": percentile(samples_ms, 50),
            "p95_ms": percentile(samples_ms, 95), "p99_ms": percentile(samples_ms, 99)}


def score_rankings(rankings: Mapping[str, Sequence[str]],
                   relevance: Mapping[str, Mapping[str, int]],
                   ineligible: Mapping[str, set[str]] | None = None) -> dict[str, float | int | None]:
    """rankings: query -> ranked doc ids; relevance: query -> {doc: grade 0..3} (complete judgments)."""
    ineligible = ineligible or {}
    answerable = [q for q in rankings if any(v >= m.REL_THRESHOLD for v in relevance[q].values())]
    out: dict[str, float | int | None] = {
        "n_queries": len(rankings), "n_queries_without_relevant": len(rankings) - len(answerable),
        "coverage": m.mean([float(len(r) > 0) for r in rankings.values()]),
        "results_for_unanswerable": sum(len(rankings[q]) for q in rankings if q not in answerable),
    }
    for k in KS_P:
        out[f"precision@{k}"] = m.mean([m.precision_at_k(rankings[q], relevance[q], k) for q in answerable])
    for k in KS_R:
        out[f"recall@{k}"] = m.mean([m.recall_at_k(rankings[q], relevance[q], k) for q in answerable])
    for k in KS_R:  # best achievable recall@k given how many relevant items exist
        out[f"recall_ceiling@{k}"] = m.mean([
            min(1.0, k / sum(v >= m.REL_THRESHOLD for v in relevance[q].values())) for q in answerable])
    out["mrr"] = m.mean([m.reciprocal_rank(rankings[q], relevance[q]) for q in answerable])
    for k in KS_N:
        out[f"ndcg@{k}"] = m.mean([m.ndcg_at_k(rankings[q], relevance[q], k) for q in answerable])
    out["hit_rate@5"] = m.mean([m.hit_rate_at_k(rankings[q], relevance[q], 5) for q in answerable])
    for k in (5, 10):
        vals = [sum(d in ineligible.get(q, set()) for d in rankings[q][:k]) / k
                for q in rankings if rankings[q]]
        out[f"ineligible_rate@{k}"] = m.mean(vals)
    return out
