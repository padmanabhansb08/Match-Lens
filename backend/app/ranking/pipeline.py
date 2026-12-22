"""Recommendation pipeline:
retrieve (hybrid, adaptive depth) -> eligibility (deterministic) -> exclude INELIGIBLE -> verification
queue -> features -> rank -> threshold -> diversity -> zero-match classification.

Nothing here can override an INELIGIBLE decision: ineligible jobs are dropped before scoring, and the
final list is assembled only from the ELIGIBLE bucket (asserted at the end).
"""
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.eligibility.engine import Candidate, EligibilityDecision, JobRequirements, Status, evaluate
from app.embeddings.indexer import SECTION
from app.embeddings.service import CachedEmbedder
from app.memory import model as MM
from app.memory.taxonomy import classify_families
from app.models.tables import Job, JobEmbedding, JobSkill, JobSource, Skill
from app.ranking import features as F
from app.ranking.config import RankingConfig
from app.ranking.zero_match import Funnel, ZeroMatch, classify
from app.retrieval import search


class RankingProfile(BaseModel):
    candidate: Candidate
    interest_text: str | None = None          # free-text goals, used for career-interest alignment
    projects_text: str | None = None
    preferred_locations: list[str] = Field(default_factory=list)   # city names or ISO countries
    work_style: str | None = None             # remote | hybrid | onsite | any
    open_to_remote: bool = True
    dismissed_job_ids: set[str] = Field(default_factory=set)       # external ids the user dismissed


@dataclass
class Scored:
    job_id: str
    score: float
    coverage: float
    contributions: dict[str, float]
    features: dict[str, float | None]
    retrieval_rank: int
    eligibility: EligibilityDecision


@dataclass
class Result:
    recommended: list[Scored] = field(default_factory=list)
    verification: list[Scored] = field(default_factory=list)
    excluded_ineligible: list[tuple[str, EligibilityDecision]] = field(default_factory=list)
    excluded_by_preferences: list[tuple[str, MM.Verdict]] = field(default_factory=list)
    funnel: Funnel = field(default_factory=Funnel)
    zero_match: ZeroMatch = ZeroMatch.NOT_ZERO
    degraded: list[str] = field(default_factory=list)       # e.g. ["semantic_unavailable"]
    latency_ms: float = 0.0
    config: RankingConfig = field(default_factory=RankingConfig)


def _requirements(job: Job, required_skills: set[str]) -> JobRequirements:
    ev = job.field_evidence or {}
    return JobRequirements(
        allowed_graduation_years=job.allowed_graduation_years, eligible_countries=job.eligible_countries,
        remote_policy=job.remote_policy, min_experience_years=job.min_experience_years,
        required_degrees=job.required_degrees, duration_months=job.duration_months,
        required_skills=required_skills,
        confidence={k: v.get("confidence", 1.0) for k, v in ev.items()},
        evidence={k: v.get("evidence", "") for k, v in ev.items()})


def _corpus_counts(s: Session, source: str, now: datetime) -> tuple[int, int, int, int, float | None]:
    base = select(Job).join(JobSource, Job.source_id == JobSource.id).where(JobSource.name == source)
    total = s.scalar(select(func.count()).select_from(base.subquery()))
    active = s.scalar(select(func.count()).select_from(
        base.where(Job.is_active.is_(True), Job.duplicate_of_id.is_(None)).subquery()))
    expired = s.scalar(select(func.count()).select_from(base.where(Job.is_active.is_(False)).subquery()))
    dups = s.scalar(select(func.count()).select_from(base.where(Job.duplicate_of_id.is_not(None)).subquery()))
    newest = s.scalar(select(func.max(Job.published_at)).join(JobSource).where(
        JobSource.name == source, Job.is_active.is_(True)))
    return total, active, expired, dups, ((now - newest).total_seconds() / 86400 if newest else None)


def job_attrs(job: Job, skills: tuple[set[str], set[str]] | None) -> MM.JobAttrs:
    req, pref = skills or (set(), set())
    names = sorted(req | pref)
    return MM.JobAttrs(city=job.location, country=job.country, work_mode=job.remote_policy,
                       families=classify_families(job.title, job.cleaned_description, names), skills=names)


def recommend(s: Session, emb: CachedEmbedder | None, profile: RankingProfile, query: str, source: str,
              config: RankingConfig | None = None, now: datetime | None = None,
              memory: list[MM.Pref] | None = None) -> Result:
    cfg, now = config or RankingConfig(), now or datetime.now(UTC)
    t0 = time.perf_counter()
    res = Result(config=cfg)
    if emb is None:
        res.degraded.append("semantic_unavailable")      # keyword-only retrieval; semantic features unknown
    f = res.funnel
    (f.corpus_total, f.corpus_active, f.corpus_expired, f.corpus_duplicates,
     f.newest_job_age_days) = _corpus_counts(s, source, now)

    # 1) retrieval with adaptive over-fetch: widen until enough candidates survive eligibility
    depth = cfg.retrieval_depth
    ranked: list[str] = []
    decisions: dict[str, EligibilityDecision] = {}
    jobs: dict[str, Job] = {}
    try:
        while True:
            ranked = (search.fts_search(s, query, source, depth) if emb is None else
                      search.hybrid_search(s, emb, query, source, k=depth, rrf_k=cfg.rrf_k, depth=depth))
            need = [e for e in ranked if e not in jobs]
            if need:
                for j in s.scalars(select(Job).join(JobSource).where(
                        JobSource.name == source, Job.external_id.in_(need))):
                    jobs[j.external_id] = j
            req_skills = _required_skills(s, [jobs[e].id for e in ranked if e in jobs])
            for e in ranked:
                if e in jobs and e not in decisions:
                    rs = req_skills.get(jobs[e].id, set()) if cfg.mandatory_skill_gate else set()
                    decisions[e] = evaluate(profile.candidate, _requirements(jobs[e], rs))
            surviving = sum(1 for e in ranked if decisions[e].status != Status.INELIGIBLE
                            and e not in profile.dismissed_job_ids)
            if surviving >= cfg.min_eligible_pool or len(ranked) < depth or depth >= cfg.max_retrieval_depth:
                break
            depth = min(depth * 2, cfg.max_retrieval_depth)
    except Exception as e:  # noqa: BLE001 - reported as RETRIEVAL_FAILURE, never as "no matches"
        f.retrieval_error = f"{type(e).__name__}: {e}"[:200]
        res.zero_match = classify(f)
        res.latency_ms = (time.perf_counter() - t0) * 1000
        return res
    f.retrieved, f.retrieval_depth_used = len(ranked), depth

    # 2) eligibility split
    eligible: list[str] = []
    verify: list[str] = []
    for e in ranked:
        if e in profile.dismissed_job_ids:
            f.dismissed += 1
        elif decisions[e].status == Status.INELIGIBLE:
            f.ineligible += 1
            res.excluded_ineligible.append((e, decisions[e]))
        elif decisions[e].status == Status.NEEDS_VERIFICATION:
            f.needs_verification += 1
            verify.append(e)
        else:
            eligible.append(e)

    # 3) features for eligible + verification candidates
    pvec = _embed_opt(emb, profile.projects_text)
    ivec = _embed_opt(emb, profile.interest_text)
    ids = [jobs[e].id for e in eligible + verify]
    jvec = _job_vectors(s, emb, ids)
    skills = _job_skill_sets(s, ids)
    rank_of = {e: i + 1 for i, e in enumerate(ranked)}

    # 3b) the user's hard preferences (versioned memory). Eligibility already ran: this can only remove more.
    if memory:
        f.eligible_before_prefs = len(eligible)
        kept_e: list[str] = []
        for e in eligible:
            v = MM.evaluate(memory, job_attrs(jobs[e], skills.get(jobs[e].id)), now)
            if v.decision == "EXCLUDE":
                f.preference_excluded += 1
                res.excluded_by_preferences.append((e, v))
            elif v.decision == "VERIFY":
                f.needs_verification += 1
                verify.append(e)
            else:
                kept_e.append(e)
        eligible = kept_e

    def score(e: str) -> Scored:
        j = jobs[e]
        req, pref = skills.get(j.id, (set(), set()))
        vals = {
            "technical": F.technical(profile.candidate.skills, req, pref),
            "project": F.semantic_fit(pvec, jvec.get(j.id), cfg.sim_lo, cfg.sim_hi),
            "interest": F.semantic_fit(ivec, jvec.get(j.id), cfg.sim_lo, cfg.sim_hi),
            "work_preference": F.work_preference(profile.work_style, j.remote_policy),
            "location": F.location(profile.preferred_locations, profile.open_to_remote, j.location,
                                   j.country, j.remote_policy, j.location),
            "freshness": F.freshness(j.published_at, now, cfg.freshness_half_life_days),
        }
        sc, cov, contrib = F.combine(vals, cfg.weights)
        return Scored(e, sc, cov, contrib, vals, rank_of[e], decisions[e])

    scored = [score(e) for e in eligible]
    order = (lambda x: (-x.score, x.retrieval_rank, x.job_id)) if cfg.rank_by == "features" \
        else (lambda x: (x.retrieval_rank, x.job_id))
    scored.sort(key=order)
    res.verification = sorted((score(e) for e in verify), key=order)

    # 4) threshold (features mode only), then 5) company diversity, then top-n
    kept: list[Scored] = []
    per_company: dict[int, int] = {}
    for sc in scored:
        if cfg.rank_by == "features" and sc.score < cfg.threshold:
            f.below_threshold += 1
            continue
        cid = jobs[sc.job_id].company_id
        if per_company.get(cid, 0) >= cfg.max_per_company:
            f.diversity_suppressed += 1
            continue
        per_company[cid] = per_company.get(cid, 0) + 1
        if len(kept) < cfg.top_n:
            kept.append(sc)
    res.recommended = kept
    f.recommended = len(kept)
    assert all(k.eligibility.status == Status.ELIGIBLE for k in kept)   # invariant, not a filter
    res.zero_match = classify(f)
    res.latency_ms = (time.perf_counter() - t0) * 1000
    return res


def _embed_opt(emb: CachedEmbedder | None, text: str | None) -> np.ndarray | None:
    return emb.embed_one(text) if (text and emb is not None) else None


def _required_skills(s: Session, job_pks: list[int]) -> dict[int, set[str]]:
    out: dict[int, set[str]] = {}
    for jid, name in s.execute(select(JobSkill.job_id, Skill.name).join(Skill).where(
            JobSkill.job_id.in_(job_pks), JobSkill.required.is_(True))):
        out.setdefault(jid, set()).add(name)
    return out


def _job_skill_sets(s: Session, job_pks: list[int]) -> dict[int, tuple[set[str], set[str]]]:
    out: dict[int, tuple[set[str], set[str]]] = {}
    for jid, name, req in s.execute(select(JobSkill.job_id, Skill.name, JobSkill.required).join(Skill).where(
            JobSkill.job_id.in_(job_pks))):
        r, p = out.setdefault(jid, (set(), set()))
        (r if req else p).add(name)
    return out


def _job_vectors(s: Session, emb: CachedEmbedder | None, job_pks: list[int]) -> dict[int, np.ndarray]:
    if emb is None:
        return {}
    rows = s.execute(select(JobEmbedding.job_id, JobEmbedding.embedding).where(
        JobEmbedding.job_id.in_(job_pks), JobEmbedding.model_name == emb.model_name,
        JobEmbedding.model_version == emb.model_version, JobEmbedding.section == SECTION)).all()
    return {jid: np.asarray(v, dtype=np.float32) for jid, v in rows}
