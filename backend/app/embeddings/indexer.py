"""Persist job embeddings in pgvector. Idempotent: a (job, section, model, version) row is only
(re)computed when missing or when the job's content_hash changed since it was embedded."""
import time
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.embeddings.service import Embedder
from app.models.tables import Job, JobEmbedding, JobSource

SECTION = "full"


@dataclass
class IndexStats:
    embedded: int = 0
    refreshed: int = 0
    skipped: int = 0
    seconds: float = 0.0


def job_text(job: Job) -> str:
    # Title + full cleaned description. Nothing is dropped: eligibility sentences stay in the text.
    return f"{job.title}\n{job.cleaned_description}"


def index_jobs(session: Session, embedder: Embedder, source_name: str | None = None,
               batch_size: int = 32) -> IndexStats:
    q = select(Job)
    if source_name:
        q = q.join(JobSource, Job.source_id == JobSource.id).where(JobSource.name == source_name)
    jobs = session.scalars(q.order_by(Job.id)).all()
    existing = {e.job_id: e for e in session.scalars(select(JobEmbedding).where(
        JobEmbedding.model_name == embedder.model_name, JobEmbedding.section == SECTION,
        JobEmbedding.model_version == embedder.model_version))}
    todo = [j for j in jobs if j.id not in existing or existing[j.id].content_hash != j.content_hash]
    stats = IndexStats(skipped=len(jobs) - len(todo))
    t0 = time.perf_counter()
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        vecs = embedder.embed([job_text(j) for j in chunk], batch_size=batch_size)
        for job, vec in zip(chunk, vecs, strict=True):
            row = existing.get(job.id)
            if row is None:
                session.add(JobEmbedding(job_id=job.id, section=SECTION, model_name=embedder.model_name,
                                         model_version=embedder.model_version, embedding=vec.tolist(),
                                         content_hash=job.content_hash))
                stats.embedded += 1
            else:
                row.embedding, row.content_hash = vec.tolist(), job.content_hash
                stats.refreshed += 1
        session.flush()  # progress is persisted per batch (interrupted runs resume without redo)
    stats.seconds = time.perf_counter() - t0
    return stats
