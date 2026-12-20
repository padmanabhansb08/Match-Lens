"""Ranking metrics. `relevance` maps doc id -> graded label 0..3; unjudged docs are absent.

Denominators:
* precision@k : k (unjudged and irrelevant results both count as non-relevant)
* recall@k    : number of judged docs with label >= threshold (None if there are none)
* ndcg@k      : ideal DCG over the judged labels (None if ideal DCG is 0)
"""
import math
from collections.abc import Mapping, Sequence

REL_THRESHOLD = 2  # "Relevant" or better


def _rel(relevance: Mapping[str, int], doc: str, thr: int) -> bool:
    return relevance.get(doc, 0) >= thr


def precision_at_k(ranked: Sequence[str], relevance: Mapping[str, int], k: int,
                   thr: int = REL_THRESHOLD) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(_rel(relevance, d, thr) for d in ranked[:k]) / k


def recall_at_k(ranked: Sequence[str], relevance: Mapping[str, int], k: int,
                thr: int = REL_THRESHOLD) -> float | None:
    total = sum(1 for v in relevance.values() if v >= thr)
    if total == 0:
        return None
    return sum(_rel(relevance, d, thr) for d in ranked[:k]) / total


def hit_rate_at_k(ranked: Sequence[str], relevance: Mapping[str, int], k: int,
                  thr: int = REL_THRESHOLD) -> float:
    return float(any(_rel(relevance, d, thr) for d in ranked[:k]))


def reciprocal_rank(ranked: Sequence[str], relevance: Mapping[str, int],
                    thr: int = REL_THRESHOLD) -> float:
    for i, d in enumerate(ranked, 1):
        if _rel(relevance, d, thr):
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevance: Mapping[str, int], k: int) -> float | None:
    """Gain = 2^rel - 1, discount = 1/log2(rank+1)."""
    def dcg(labels: Sequence[int]) -> float:
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(labels[:k]))
    ideal = dcg(sorted(relevance.values(), reverse=True))
    if ideal == 0:
        return None
    return dcg([relevance.get(d, 0) for d in ranked[:k]]) / ideal


def mean(values: Sequence[float | None]) -> float | None:
    """Average ignoring unavailable (None) values; None if nothing is available."""
    xs = [v for v in values if v is not None]
    return sum(xs) / len(xs) if xs else None
