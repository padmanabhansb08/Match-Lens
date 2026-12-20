"""In-memory BM25 reference implementation (offline baseline for the evaluation harness).

This is NOT the PostgreSQL full-text search path; it exists so metrics can be computed
without a database. Results from the two must be reported separately.
"""
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9+#.]+")


def tokenize(text: str) -> list[str]:
    return [t.strip(".") for t in _TOKEN.findall(text.lower()) if t.strip(".")]


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = {i: Counter(tokenize(t)) for i, t in docs.items()}
        self.len = {i: sum(c.values()) for i, c in self.tf.items()}
        self.avg = (sum(self.len.values()) / len(docs)) if docs else 0.0
        df: Counter[str] = Counter()
        for c in self.tf.values():
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q = tokenize(query)
        out: list[tuple[str, float]] = []
        for doc, tf in self.tf.items():
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if not f:
                    continue
                norm = f + self.k1 * (1 - self.b + self.b * self.len[doc] / (self.avg or 1))
                s += self.idf[t] * f * (self.k1 + 1) / norm
            if s > 0:
                out.append((doc, s))
        out.sort(key=lambda x: (-x[1], x[0]))
        return out[:top_k]
