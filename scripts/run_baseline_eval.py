"""Baseline retrieval experiments: in-memory BM25 vs PostgreSQL full-text search.

Scored on dev + val profiles of dataset synthetic-derived/v1. The TEST split is never read here.
Pool = active, non-duplicate jobs in the DB. Labels are DERIVED (not human-reviewed).
Writes evaluations/reports/<experiment_id>.{json,csv,md} and one `experiments` row per method.
  python scripts/run_baseline_eval.py [--dataset v1|v2] [--reps 20] [--no-db-record]
"""
import argparse
import csv
import json
import platform
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from sqlalchemy import create_engine, select, text  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.evaluations.runner import latency_summary, score_rankings  # noqa: E402
from app.models.tables import Experiment, Job, JobSource  # noqa: E402
from app.retrieval.bm25 import BM25, tokenize  # noqa: E402

URL = "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens"
TOP_K = 10
SPLITS = ("dev", "val")
FAMILY_QUERY = {"ai": "AI engineering internship", "backend": "backend engineering internship",
                "frontend": "frontend engineering internship", "mobile": "mobile developer internship",
                "data": "data science internship", "general": "software engineering internship",
                "embedded": "embedded systems firmware internship"}
STOP = set("a an and are as at be by can for from i in is it of on or that the to with my me we our "
           "how well them they their who what when where which will want like enjoy using use some "
           "this these those every day people real".split())  # applied equally to both methods
QUERY_SETS = ("structured", "natural")


def build_queries(profile: dict, qset: str) -> dict[str, str]:
    """query_id -> text. natural = intent statement + 2 variants (ids profile#0..2)."""
    if qset == "natural":
        texts = [profile["intent_statement"], *profile.get("intent_variants", [])]
        return {f"{profile['key']}#{i}": t for i, t in enumerate(texts)}
    return {f"{profile['key']}#0": build_query(profile, qset)}


def build_query(profile: dict, qset: str) -> str:
    """Deterministic query from stated interests only (no label/ground-truth access).
    structured = family phrase + skills (shares vocabulary with job titles -> easy for keywords)
    natural    = free-text intent statement written without title words (the harder case)"""
    if qset == "natural":
        return profile["intent_statement"]
    return " ".join([FAMILY_QUERY[f] for f in profile["primary_families"]] + profile["skills"])


def pg_or_query(q: str) -> str:
    toks = [t for t in dict.fromkeys(tokenize(q)) if t not in STOP]
    return " | ".join(re.sub(r"[^a-z0-9]", "", t) for t in toks if re.sub(r"[^a-z0-9]", "", t))


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001  (not a git repository yet)
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--dataset", choices=["v1", "v2"], default="v1")
    ap.add_argument("--methods", choices=["keyword", "all"], default="keyword",
                    help="all = keyword + semantic (pgvector) + RRF hybrids (needs indexed embeddings)")
    ap.add_argument("--no-db-record", action="store_true")
    args = ap.parse_args()

    profiles = [p for p in json.loads((ROOT / "data/fixtures/profiles.json").read_text("utf-8"))["profiles"]
                if p["split"] in SPLITS]
    ds = args.dataset
    source_name = "synthetic-dev" if ds == "v1" else f"synthetic-dev-{ds}"
    labels = list(csv.DictReader((ROOT / f"evaluations/datasets/{ds}/labels.csv").open(encoding="utf-8")))
    relevance: dict[str, dict[str, int]] = {}
    ineligible: dict[str, set[str]] = {}
    for r in labels:
        if r["split"] in SPLITS:
            relevance.setdefault(r["profile_key"], {})[r["job_external_id"]] = int(r["relevance"])
            if r["eligibility"] == "INELIGIBLE":
                ineligible.setdefault(r["profile_key"], set()).add(r["job_external_id"])

    engine = create_engine(URL)
    with Session(engine) as s:
        jobs = s.scalars(select(Job).join(JobSource, Job.source_id == JobSource.id).where(
            JobSource.name == source_name, Job.is_active.is_(True), Job.duplicate_of_id.is_(None))).all()
        pool = {j.external_id: j for j in jobs}

        bm25 = BM25({eid: f"{j.title} {j.cleaned_description}" for eid, j in pool.items()})

        def run_bm25(q: str) -> list[str]:
            return [d for d, _ in bm25.search(" ".join(t for t in tokenize(q) if t not in STOP), TOP_K)]

        sql = text("""select j.external_id from jobs j join job_sources js on js.id = j.source_id
                      where js.name = :src and j.is_active and j.duplicate_of_id is null
                        and j.search_vector @@ to_tsquery('english', :q)
                      order by ts_rank(j.search_vector, to_tsquery('english', :q)) desc, j.external_id
                      limit :k""")

        def run_pg(q: str) -> list[str]:
            expr = pg_or_query(q)
            return list(s.execute(sql, {"q": expr, "k": TOP_K, "src": source_name}).scalars()) if expr else []

        methods = {"keyword_bm25_inmemory": run_bm25, "keyword_postgres_fts": run_pg}
        emb = None
        if args.methods == "all":
            from app.embeddings.service import CachedEmbedder, SentenceTransformerEmbedder
            from app.retrieval import search as srch
            emb = CachedEmbedder(SentenceTransformerEmbedder())
            emb.embed_one("warm-up")  # model load is not part of per-query latency
            emb.clear()
            emb.latencies_ms.clear()

            def run_sem(q: str) -> list[str]:
                emb.clear()  # cold path: every call pays the query-embedding cost
                return [d for d, _ in srch.semantic_search(s, emb, q, source_name, TOP_K)]

            def make_hybrid(rrf_k: int):  # type: ignore[no-untyped-def]
                def run(q: str) -> list[str]:
                    emb.clear()
                    return srch.hybrid_search(s, emb, q, source_name, TOP_K, rrf_k=rrf_k)
                return run

            methods["semantic_pgvector_cosine"] = run_sem
            for rk in (10, 60, 100):
                methods[f"hybrid_fts_semantic_rrf{rk}"] = make_hybrid(rk)
        stamp = datetime.now(UTC)
        pref = "baseline" if args.methods == "keyword" else "eval"
        env = {"python": platform.python_version(), "platform": platform.platform(),
               "processor": platform.processor(), "pool_size": len(pool),
               "note": "tiny corpus; latency is NOT representative of scale"}
        out_dir = ROOT / "evaluations" / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {}
        for (qset, (name, fn)) in [(q, kv) for q in QUERY_SETS for kv in methods.items()]:
            queries, qprof = {}, {}
            for p in profiles:
                for qid, text_ in build_queries(p, qset).items():
                    queries[qid], qprof[qid] = text_, p
            q_rel = {q: relevance[p["key"]] for q, p in qprof.items()}
            q_inel = {q: ineligible.get(p["key"], set()) for q, p in qprof.items()}
            t0 = time.perf_counter()
            per_split, lat = {}, []
            for rep in range(args.reps):
                for qid, text_ in queries.items():
                    a = time.perf_counter()
                    res = fn(text_)
                    lat.append((time.perf_counter() - a) * 1000)
                    unjudged = [d for d in res if d not in q_rel[qid]]
                    if unjudged:  # guards against pool/label mismatch (found by a suspicious P@1)
                        raise RuntimeError(f"{name}: {qid} returned unjudged docs {unjudged[:3]}")
                    if rep == 0:
                        per_split.setdefault(qprof[qid]["split"], {})[qid] = res
            rankings_all = {k: v for sp in per_split.values() for k, v in sp.items()}
            metrics = {sp: score_rankings(r, q_rel, q_inel) for sp, r in per_split.items()}
            metrics["all(dev+val)"] = score_rankings(rankings_all, q_rel, q_inel)
            exp_id = f"{pref}-{ds}-{name}-{qset}-{stamp:%Y%m%dT%H%M%SZ}"
            config = {"experiment_id": exp_id, "method": name, "dataset": f"synthetic-derived/{ds}",
                      "label_source": "derived (0 human-reviewed)", "splits_scored": list(SPLITS),
                      "test_split_used": False, "top_k": TOP_K, "pool": "active & non-duplicate",
                      "query_set": qset, "reps_for_latency": args.reps,
                      "embedding_model": (f"{emb.model_name} ({emb.model_version})" if emb and "semantic" in name or "hybrid" in name else None),
                      "embedding_dims": (emb.dim if emb and ("semantic" in name or "hybrid" in name) else None),
                      "rrf_k": (int(name.split("rrf")[-1]) if "rrf" in name else None),
                      "hybrid_depth": (50 if "hybrid" in name else None), "reranker": None, "ranking_weights": None,
                      "llm": None, "random_seed": None, "git_commit": git_commit()}
            report = {"config": config, "environment": env, "metrics": metrics,
                      "latency": latency_summary(lat), "queries": queries, "n_queries_per_split": {k: len(v) for k, v in per_split.items()},
                      "rankings": rankings_all, "runtime_seconds": time.perf_counter() - t0}
            (out_dir / f"{exp_id}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
            with (out_dir / f"{exp_id}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["experiment_id", "method", "split", "metric", "value"])
                for sp, mm in metrics.items():
                    for k, v in mm.items():
                        w.writerow([exp_id, name, sp, k, "" if v is None else f"{v:.4f}" if isinstance(v, float) else v])
            if not args.no_db_record:
                s.add(Experiment(git_commit=config["git_commit"], config=config, environment=env,
                                 metrics={"metrics": metrics, "latency": report["latency"]},
                                 runtime_seconds=report["runtime_seconds"], errors=None))
            summary[(qset, name)] = (exp_id, metrics, report["latency"])
        if not args.no_db_record:
            s.commit()

    cols = ["precision@1", "precision@5", "precision@10", "recall@5", "recall@10", "recall_ceiling@10", "mrr", "ndcg@5",
            "ndcg@10", "hit_rate@5", "coverage", "ineligible_rate@5"]
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    md = ["# Baseline retrieval results", "",
          f"Run {stamp:%Y-%m-%d %H:%M} UTC. Dataset synthetic-derived/{ds}; **labels are derived, not "
          "human-reviewed**. Pool: active, non-duplicate jobs. Test split not used.", ""]
    for qset in QUERY_SETS:
        for split in (*SPLITS, "all(dev+val)"):
            md += [f"## {qset} queries - {split}", "", "| method | " + " | ".join(cols) + " |",
                   "|---|" + "---|" * len(cols)]
            for (qs, name), (_, mm, _) in summary.items():
                if qs == qset:
                    md.append(f"| {name} | " + " | ".join(fmt(mm[split][c]) for c in cols) + " |")
            n = next(v for k, v in summary.items() if k[0] == qset)[1][split]
            md += ["", f"Queries: {n['n_queries']}, without any relevant job: {n['n_queries_without_relevant']}; "
                   "results still returned for those: " + ", ".join(
                       f"{k[1]}={v[1][split]['results_for_unanswerable']}"
                       for k, v in summary.items() if k[0] == qset), ""]
    md += ["## Latency (ms, per query, in-process)", "", "| query set / method | n | p50 | p95 | p99 |", "|---|---|---|---|---|"]
    for (qs, name), (_, _, lt) in summary.items():
        md.append(f"| {qs} / {name} | {int(lt['n'])} | {lt['p50_ms']:.3f} | {lt['p95_ms']:.3f} | {lt['p99_ms']:.3f} |")
    md += ["", f"Environment: {env}", "", "Experiments: " + ", ".join(v[0] for v in summary.values())]
    (out_dir / f"{pref}-{ds}-{stamp:%Y%m%dT%H%M%SZ}.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
