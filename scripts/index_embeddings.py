"""Embed jobs into pgvector (idempotent). python scripts/index_embeddings.py [--source synthetic-dev-v2]"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.embeddings.indexer import index_jobs, job_text  # noqa: E402
from app.embeddings.service import SentenceTransformerEmbedder  # noqa: E402
from app.models.tables import Job, JobSource  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--source", action="append", required=True)
ap.add_argument("--url", default="postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens")
a = ap.parse_args()
emb = SentenceTransformerEmbedder()
with Session(create_engine(a.url)) as s, s.begin():
    for src in a.source:
        jobs = s.scalars(select(Job).join(JobSource).where(JobSource.name == src)).all()
        counts = emb.token_counts([job_text(j) for j in jobs])
        over = sum(c > emb.max_tokens for c in counts)
        st = index_jobs(s, emb, src)
        print(f"{src}: jobs={len(jobs)} embedded={st.embedded} refreshed={st.refreshed} skipped={st.skipped} "
              f"seconds={st.seconds:.1f} | tokens max={max(counts)} mean={sum(counts)/len(counts):.0f} "
              f"truncated(>{emb.max_tokens})={over} | {emb.model_name} {emb.model_version} dim={emb.dim}")
