"""Measure a REAL configured LLM provider (and only that). Never fabricates numbers.

  MATCHLENS_LLM_PROVIDER=ollama MATCHLENS_LLM_MODEL=llama3.2 python scripts/run_llm_eval.py
  python scripts/run_llm_eval.py --selftest      # plumbing check against a MOCK transport; NOT a measurement

Part A  preference extraction on the 24 paraphrase statements (rules refuse most of them): how many are
        understood, left unchanged, proposed-for-confirmation, or wrongly applied.
Part B  evidence-grounded explanations for N real pipeline recommendations: grounded-claim rate, rejected
        (unsupported) claims, fallback rate, latency, tokens, optional cost.
Exits with code 2 and records nothing when no provider is configured."""
import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
import httpx  # noqa: E402
from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

import run_baseline_eval as base  # noqa: E402
import run_memory_eval as mem  # noqa: E402
import run_ranking_eval as rr  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.embeddings.service import CachedEmbedder, SentenceTransformerEmbedder  # noqa: E402
from app.evaluations.runner import latency_summary  # noqa: E402
from app.explanations import adapters  # noqa: E402
from app.explanations.service import explain  # noqa: E402
from app.llm.adapters import OllamaProvider  # noqa: E402
from app.llm.base import ResilientProvider  # noqa: E402
from app.llm.factory import build_provider  # noqa: E402
from app.memory import model as M  # noqa: E402
from app.memory.llm_extractor import parse_statement  # noqa: E402
from app.models.tables import Experiment, Job, JobSource  # noqa: E402
from app.ranking import pipeline  # noqa: E402
from app.ranking.config import RankingConfig  # noqa: E402

NOW = datetime(2026, 12, 20, tzinfo=UTC)


def mock_provider() -> ResilientProvider:
    def h(r: httpx.Request):
        return httpx.Response(200, json={"message": {"content": json.dumps({"intents": [], "claims": [],
                                                                            "unclear": ["selftest"]})},
                                         "prompt_eval_count": 1, "eval_count": 1, "done_reason": "stop"})
    return ResilientProvider(OllamaProvider("selftest-mock", client=httpx.Client(transport=httpx.MockTransport(h))))


def part_a(provider):
    items = json.loads((ROOT / "evaluations/datasets/memory_paraphrases_v1.json").read_text("utf-8"))["items"]
    tally = {"correct": 0, "unchanged_safe": 0, "pending_for_confirmation": 0, "WRONG_APPLIED": 0}
    rows = []
    for it in items:
        prefs = []
        for st in it["prior"]:
            prefs, _ = mem.say(prefs, st, NOW)
        before = mem.live_set(prefs, NOW)
        parsed = parse_statement(it["statement"], NOW, provider)
        cur = prefs
        for clause, intent in parsed.apply_now:
            out = M.apply(cur, intent, clause, NOW)
            cur = out.prefs
        applied_only = mem.live_set(cur, NOW)
        confirmed = cur
        for clause, d in parsed.pending:                    # as if the user confirmed every proposal
            confirmed = M.apply(confirmed, M.intent_from_dict(d), clause, NOW).prefs
        want = before if it["expected_live"] is None else sorted(mem.key(x) for x in it["expected_live"])
        if applied_only != before and applied_only != want:
            v = "WRONG_APPLIED"                              # changed state without confirmation AND is wrong
        elif mem.live_set(confirmed, NOW) == want and (applied_only != before or parsed.pending or want == before):
            v = "correct" if applied_only == want else "pending_for_confirmation"
        else:
            v = "unchanged_safe" if applied_only == before else "WRONG_APPLIED"
        tally[v] += 1
        rows.append({"statement": it["statement"], "verdict": v, "llm_clauses": len(parsed.llm_used_for),
                     "rejected": len(parsed.rejected)})
    n = len(items)
    return {"n": n, **tally, "correct_or_pending_correct_rate": (tally["correct"] + tally["pending_for_confirmation"]) / n,
            "wrong_applied_rate": tally["WRONG_APPLIED"] / n, "rows": rows}


def part_b(provider, limit):
    profiles = {p["key"]: p for p in json.loads((ROOT / "data/fixtures/profiles.json").read_text("utf-8"))["profiles"]
                if p["split"] in ("dev", "val")}
    emb = CachedEmbedder(SentenceTransformerEmbedder())
    stats = {"explanations": 0, "llm_used": 0, "fell_back": 0, "claims_kept": 0, "claims_rejected": 0}
    reasons: dict[str, int] = {}
    lat = []
    with Session(create_engine(base.URL)) as s:
        for qid, (p, text_) in {q: (p, t) for p in profiles.values()
                                for q, t in base.build_queries(p, "natural").items()}.items():
            if stats["explanations"] >= limit:
                break
            prof = rr.to_profile(p)
            res = pipeline.recommend(s, emb, prof, text_, "synthetic-dev-v2", RankingConfig(threshold=0.5), NOW)
            facts = adapters.profile_to_facts(prof)
            for sc in res.recommended[:2]:
                job = s.scalars(select(Job).join(JobSource).where(JobSource.name == "synthetic-dev-v2",
                                                                  Job.external_id == sc.job_id)).one()
                t0 = time.perf_counter()
                e = explain(adapters.job_to_doc(s, job), facts, adapters.score_info(sc), sc.eligibility, sc.job_id,
                            provider, timeout_s=60)
                lat.append((time.perf_counter() - t0) * 1000)
                stats["explanations"] += 1
                if e.method == "llm":
                    stats["llm_used"] += 1
                    stats["claims_kept"] += len(e.claims)
                    stats["claims_rejected"] += len(e.rejected)
                else:
                    stats["fell_back"] += 1
                    reasons[e.fallback_reason or "?"] = reasons.get(e.fallback_reason or "?", 0) + 1
                    stats["claims_rejected"] += len(e.rejected)
    total = stats["claims_kept"] + stats["claims_rejected"]
    return {**stats, "fallback_reasons": reasons, "unsupported_claim_rate": (stats["claims_rejected"] / total) if total
            else None, "latency_ms": latency_summary(lat)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--limit", type=int, default=30)
    a = ap.parse_args()
    provider = mock_provider() if a.selftest else build_provider(Settings())
    if provider is None:
        print("NOT RUN: no LLM provider configured (set MATCHLENS_LLM_PROVIDER/_MODEL[/_API_KEY/_BASE_URL]). "
              "No results recorded; nothing is claimed about LLM quality.")
        sys.exit(2)
    report = {"config": {"provider": provider.name, "model": provider.model, "selftest_mock": a.selftest,
                         "dataset": "synthetic v2 / paraphrases v1 (author-written, derived labels)"},
              "part_a_preference_extraction": part_a(provider), "part_b_explanations": part_b(provider, a.limit)}
    st = provider.stats
    report["provider_stats"] = {"calls": st.calls, "successes": st.successes, "failures": st.failures,
                                "retries": st.retries, "prompt_tokens": st.prompt_tokens,
                                "completion_tokens": st.completion_tokens,
                                "latency_ms": latency_summary(st.latencies_ms)}
    report["environment"] = {"python": platform.python_version()}
    if a.selftest:
        print("SELFTEST ONLY (mock transport, not an LLM measurement); nothing recorded.")
        print(json.dumps({k: v for k, v in report.items()}, indent=1, default=str)[:3000])
        return
    out = ROOT / "evaluations/reports" / f"llm-{provider.name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(report, indent=1, default=str), "utf-8")
    with Session(create_engine(base.URL)) as s, s.begin():
        s.add(Experiment(config=report["config"], environment=report["environment"],
                         metrics={k: v for k, v in report.items() if k not in ("config", "environment")}))
    print(json.dumps(report, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
