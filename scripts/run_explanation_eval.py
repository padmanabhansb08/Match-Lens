"""Explanation evaluation on real pipeline output (dataset v2, dev+val queries, derived labels).

Measures (all on TEMPLATE explanations; no LLM provider is configured, so no LLM quality is measured):
  * claims produced vs rejected by the independent validator (any rejection = generator bug)
  * unknown-disclosure rate: every job field that is NULL must appear as an explicit unknown claim
  * consistency: two generations are identical
  * adversarial detection: deliberately CONSTRUCTED bad claims (mutations of valid claims) must be rejected
  * latency of generate + validate
"""
import json
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

import run_baseline_eval as base  # noqa: E402
import run_ranking_eval as rr  # noqa: E402
from app.embeddings.service import CachedEmbedder, SentenceTransformerEmbedder  # noqa: E402
from app.evaluations.runner import latency_summary  # noqa: E402
from app.explanations import adapters  # noqa: E402
from app.explanations.schemas import Explanation  # noqa: E402
from app.explanations.service import explain  # noqa: E402
from app.explanations.validator import validate  # noqa: E402
from app.models.tables import Experiment, Job, JobSource  # noqa: E402
from app.ranking import pipeline  # noqa: E402
from app.ranking.config import RankingConfig  # noqa: E402

NOW = datetime(2026, 12, 20, tzinfo=UTC)
SOURCE = "synthetic-dev-v2"


def mutations(expl: Explanation, rng: random.Random):
    """Yield (kind, bad_claim) built from valid claims. Deliberately constructed attacks."""
    for c in expl.claims:
        je, ce = c.job_evidence, c.candidate_evidence
        if je and je.start >= 0:
            yield "shifted_offsets", c.model_copy(update={"job_evidence": je.model_copy(
                update={"start": je.start + 3, "end": je.end + 3})})
            yield "fabricated_excerpt", c.model_copy(update={"job_evidence": je.model_copy(
                update={"excerpt": je.excerpt + " and 5 years of Rust"})})
        if je and c.section in ("strengths", "missing") and je.level in ("mandatory", "preferred"):
            yield "flipped_requirement_level", c.model_copy(update={"job_evidence": je.model_copy(
                update={"level": "preferred" if je.level == "mandatory" else "mandatory"})})
        if c.section == "strengths" and ce:
            yield "invented_candidate_skill", c.model_copy(update={"candidate_evidence": ce.model_copy(
                update={"value": ["rust"]})})
        if c.section == "requirements" and ce and isinstance(ce.value, int):
            yield "wrong_candidate_value", c.model_copy(update={"candidate_evidence": ce.model_copy(
                update={"value": ce.value + 7})})
        yield "hiring_probability", c.model_copy(update={"text": c.text + " You have a 90% chance of being hired."})


def main() -> None:
    profiles = {p["key"]: p for p in json.loads((ROOT / "data/fixtures/profiles.json").read_text("utf-8"))["profiles"]
                if p["split"] in ("dev", "val")}
    queries = {qid: (p, t) for p in profiles.values() for qid, t in base.build_queries(p, "natural").items()}
    emb = CachedEmbedder(SentenceTransformerEmbedder())
    emb.embed_one("warm-up")
    rng = random.Random(1)
    stats = {"explanations": 0, "claims": 0, "rejected_valid_template_claims": 0, "unknown_claims": 0,
             "null_fields_expected": 0, "null_fields_disclosed": 0, "inconsistent": 0, "fallback_ok": 0,
             "empty_explanations": 0}
    attack = {}
    lat = []
    sections = {}
    with Session(create_engine(base.URL)) as s:
        cfg = RankingConfig(threshold=0.5)
        for qid, (p, text_) in queries.items():
            prof = rr.to_profile(p)
            res = pipeline.recommend(s, emb, prof, text_, SOURCE, cfg, NOW)
            facts = adapters.profile_to_facts(prof)
            for sc in res.recommended + res.verification:
                job = s.scalars(select(Job).join(JobSource).where(JobSource.name == SOURCE,
                                                                  Job.external_id == sc.job_id)).one()
                doc = adapters.job_to_doc(s, job)
                t0 = time.perf_counter()
                e1 = explain(doc, facts, adapters.score_info(sc), sc.eligibility, sc.job_id, None)
                lat.append((time.perf_counter() - t0) * 1000)
                e2 = explain(doc, facts, adapters.score_info(sc), sc.eligibility, sc.job_id, None)
                stats["explanations"] += 1
                stats["claims"] += len(e1.claims) + len(e1.rejected)
                stats["rejected_valid_template_claims"] += len(e1.rejected)
                stats["unknown_claims"] += sum(c.status == "UNKNOWN" for c in e1.claims)
                stats["inconsistent"] += e1.model_dump() != e2.model_dump()
                stats["fallback_ok"] += e1.method == "template" and e1.fallback_reason == "llm_disabled" and bool(e1.claims)
                stats["empty_explanations"] += not e1.claims
                for c in e1.claims:
                    sections[c.section] = sections.get(c.section, 0) + 1
                for fld in ("allowed_graduation_years", "remote_policy"):
                    if doc.fields.get(fld) in (None, [], ""):
                        stats["null_fields_expected"] += 1
                        stats["null_fields_disclosed"] += any(c.absent_field == fld for c in e1.claims)
                if not doc.skills:
                    stats["null_fields_expected"] += 1
                    stats["null_fields_disclosed"] += any(c.absent_field == "skills" for c in e1.claims)
                for kind, bad in mutations(e1, rng):
                    out = validate(Explanation(job_id=sc.job_id, method="llm", claims=[bad]), doc, facts)
                    k = attack.setdefault(kind, [0, 0])
                    k[0] += 1
                    k[1] += bool(out.rejected and not out.claims)
        n = stats["explanations"]
        report = {
            "config": {"dataset": "synthetic-derived/v2", "label_source": "derived", "llm_provider": "none (template only)",
                       "adversarial_claims": "deliberately constructed mutations of valid claims",
                       "ranking_threshold": cfg.threshold, "test_split_used": False},
            "stats": stats, "claims_by_section": sections,
            "validator_rejection_of_template_claims": stats["rejected_valid_template_claims"] / max(stats["claims"], 1),
            "unknown_disclosure_rate": (stats["null_fields_disclosed"] / stats["null_fields_expected"]
                                        if stats["null_fields_expected"] else None),
            "consistency_rate": 1 - stats["inconsistent"] / max(n, 1),
            "adversarial_detection": {k: {"n": v[0], "rejected": v[1], "rate": v[1] / v[0]} for k, v in attack.items()},
            "latency_ms_generate_and_validate": latency_summary(lat)}
        out = ROOT / "evaluations/reports" / f"explain-v2-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
        out.write_text(json.dumps(report, indent=1), "utf-8")
        s.add(Experiment(config=report["config"], environment={"model": emb.model_name},
                         metrics={k: v for k, v in report.items() if k != "config"}, errors=None))
        s.commit()
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
