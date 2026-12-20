"""Retrieval over PostgreSQL: keyword (FTS), semantic (pgvector cosine), hybrid (RRF)."""
import re
from collections.abc import Sequence

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.embeddings.indexer import SECTION
from app.embeddings.service import CachedEmbedder
from app.retrieval.bm25 import tokenize
from app.retrieval.rrf import rrf_fuse

STOPWORDS = set("a an and are as at be by can for from i in is it of on or that the to with my me we our "
                "how well them they their who what when where which will want like enjoy using use some "
                "this these those every day people real".split())

_FTS = text("""select j.external_id from jobs j join job_sources js on js.id = j.source_id
               where js.name = :src and j.is_active and j.duplicate_of_id is null
                 and j.search_vector @@ to_tsquery('english', :q)
               order by ts_rank(j.search_vector, to_tsquery('english', :q)) desc, j.external_id
               limit :k""")
_SEM = text("""select j.external_id, 1 - (e.embedding <=> cast(:v as vector)) as sim
               from job_embeddings e join jobs j on j.id = e.job_id join job_sources js on js.id = j.source_id
               where js.name = :src and j.is_active and j.duplicate_of_id is null
                 and e.model_name = :m and e.model_version = :mv and e.section = :sec
               order by e.embedding <=> cast(:v as vector), j.external_id
               limit :k""")


def or_query(q: str) -> str:
    toks = [re.sub(r"[^a-z0-9]", "", t) for t in dict.fromkeys(tokenize(q)) if t not in STOPWORDS]
    return " | ".join(t for t in toks if t)


def fts_search(s: Session, query: str, source: str, k: int = 10) -> list[str]:
    expr = or_query(query)
    return list(s.execute(_FTS, {"q": expr, "k": k, "src": source}).scalars()) if expr else []


def semantic_search(s: Session, emb: CachedEmbedder, query: str, source: str, k: int = 10
                    ) -> list[tuple[str, float]]:
    vec = emb.embed_one(query)
    literal = "[" + ",".join(f"{x:.7f}" for x in vec) + "]"
    rows = s.execute(_SEM, {"v": literal, "src": source, "m": emb.model_name, "mv": emb.model_version,
                            "sec": SECTION, "k": k}).all()
    return [(r[0], float(r[1])) for r in rows]


def hybrid_search(s: Session, emb: CachedEmbedder, query: str, source: str, k: int = 10,
                  rrf_k: int = 60, depth: int = 50) -> list[str]:
    """RRF over the top-`depth` of each ranker. Over-fetching (depth > k) lets a document that is
    mid-list in one ranker still be lifted by the other."""
    kw = fts_search(s, query, source, depth)
    sem = [d for d, _ in semantic_search(s, emb, query, source, depth)]
    return [d for d, _ in rrf_fuse({"keyword": kw, "semantic": sem}, k=rrf_k)][:k]


def fuse_rankings(rankings: dict[str, Sequence[str]], rrf_k: int = 60, k: int = 10) -> list[str]:
    return [d for d, _ in rrf_fuse(rankings, k=rrf_k)][:k]
