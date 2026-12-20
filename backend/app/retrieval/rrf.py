"""Reciprocal Rank Fusion: score(d) = sum over rankers of 1 / (k + rank_r(d)), rank from 1.

Works on ranks, not raw scores, so BM25 and cosine similarity never need normalising.
"""
from collections.abc import Mapping, Sequence


def rrf_fuse(rankings: Mapping[str, Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    if k < 0:
        raise ValueError("k must be >= 0")
    scores: dict[str, float] = {}
    for ranked in rankings.values():
        seen: set[str] = set()
        rank = 0
        for doc in ranked:
            if doc in seen:  # duplicate within one list: keep first occurrence only
                continue
            seen.add(doc)
            rank += 1
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))  # deterministic ties
