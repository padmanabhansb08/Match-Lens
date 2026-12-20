"""Ranking-stage evaluation on a derived-label dataset (dev+val only; test split never read).

Stages compared (each adds one thing):
  R0 retrieval_only      hybrid top-10, no eligibility                (what a plain search returns)
  R1 +eligibility        hybrid order, INELIGIBLE removed, verification queue split off
  R2 +feature_ranking    same candidates re-ranked by the weighted features
  R3 +threshold+diversity  R2 with a score threshold (chosen on DEV only) and max 2 per company
  R2x ablation           R2 with the technical (skill-overlap) feature removed: the label rubric also uses
                         skill overlap, so R2 - R2x estimates how much of R2's gain is circular
Relevance for list metrics = label relevance when the pair is ELIGIBLE, active and not a duplicate copy,
else 0 (so a topically perfect but ineligible job counts as WRONG).
  python scripts/run_ranking_eval.py [--dataset v2] [--no-db-record]
"""
import argparse
import csv
import json
import platform
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

import run_baseline_eval as base  # noqa: E402
from app.eligibility.engine import Candidate  # noqa: E402
from app.embeddings.service import CachedEmbedder, SentenceTransformerEmbedder  # noqa: E402
from app.evaluations import metrics as m  # noqa: E402
from app.evaluations.runner import latency_summary, score_rankings  # noqa: E402
from app.models.tables import Experiment  # noqa: E402
from app.ranking import pipeline  # noqa: E402
from app.ranking.config import RankingConfig, Weights  # noqa: E402
from app.retrieval import search  # noqa: E402

NOW = datetime(2026, 12, 20, tzinfo=UTC)
THRESHOLDS = [round(0.05 * i, 2) for i in range(0, 15)]


def to_profile(p: dict) -> pipeline.RankingProfile:
    return pipeline.RankingProfile(
        candidate=Candidate(graduation_year=p["graduation_year"], country=p["country"],
                            remote_only=p["remote_only"], skills=set(p["skills"]),
                            experience_years=p["experience_years"]),
        interest_text=p["intent_statement"], projects_text=" ".join(p.get("projects", [])) or None,
        preferred_locations=p.get("preferred_locations", []), work_style=p.get("work_style"),
        open_to_remote=p.get("open_to_remote", True))


def list_f1(ranked: list[str], rel: dict[str, int], n: int = 10) -> float:
    """Abstention-aware F1 used ONLY to pick the threshold on dev."""
    relevant = {d for d, g in rel.items() if g >= m.REL_THRESHOLD}
    if not relevant:
        return 1.0 if not ranked else 0.0
    if not ranked:
        return 0.0
    hit = len(set(ranked) & relevant)
    p, r = hit / len(ranked), hit / min(n, len(relevant))
    return 0.0 if hit == 0 else 2 * p * r / (p + r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="v2")
    ap.add_argument("--no-db-record", action="store_true")
    args = ap.parse_args()
    ds = args.dataset
    source = "synthetic-dev" if ds == "v1" else f"synthetic-dev-{ds}"
    profiles = {p["key"]: p for p in json.loads((ROOT / "data/fixtures/profiles.json").read_text("utf-8"))["profiles"]
                if p["split"] in ("dev", "val")}
    labels = list(csv.DictReader((ROOT / f"evaluations/datasets/{ds}/labels.csv").open(encoding="utf-8")))
    eff: dict[str, dict[str, int]] = {}
    inel: dict[str, set[str]] = {}
    verify_lbl: dict[str, set[str]] = {}
    for r in labels:
        if r["split"] not in ("dev", "val"):
            continue
        k = r["profile_key"]
        ok = r["eligibility"] == "ELIGIBLE" and r["active"] == "1" and not r["duplicate_of"]
        eff.setdefault(k, {})[r["job_external_id"]] = int(r["relevance"]) if ok else 0
        if r["eligibility"] == "INELIGIBLE":
            inel.setdefault(k, set()).add(r["job_external_id"])
        if r["eligibility"] == "NEEDS_VERIFICATION":
            verify_lbl.setdefault(k, set()).add(r["job_external_id"])
    queries = {qid: (p, t) for p in profiles.values() for qid, t in base.build_queries(p, "natural").items()}
    q_rel = {q: eff[p["key"]] for q, (p, _) in queries.items()}
    q_inel = {q: inel.get(p["key"], set()) for q, (p, _) in queries.items()}
    split_of = {q: p["split"] for q, (p, _) in queries.items()}
    has_rel = {q: any(g >= m.REL_THRESHOLD for g in q_rel[q].values()) for q in queries}

    emb = CachedEmbedder(SentenceTransformerEmbedder())
    emb.embed_one("warm-up")
    stamp = datetime.now(UTC)
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "embedding_model": f"{emb.model_name} ({emb.model_version})", "dims": emb.dim}

    with Session(create_engine(base.URL)) as s:
        def run_all(cfg: RankingConfig, retrieval_only: bool = False):
            out, lat, extra = {}, [], {}
            for qid, (p, text_) in queries.items():
                emb.clear()
                t0 = time.perf_counter()
                if retrieval_only:
                    out[qid] = search.hybrid_search(s, emb, text_, source, 10, rrf_k=cfg.rrf_k, depth=50)
                    extra[qid] = None
                else:
                    r = pipeline.recommend(s, emb, to_profile(p), text_, source, cfg, NOW)
                    out[qid] = [x.job_id for x in r.recommended]
                    extra[qid] = r
                lat.append((time.perf_counter() - t0) * 1000)
            return out, lat, extra

        # threshold sweep (full R3 pipeline), selection on DEV only
        sweep = {}
        for th in THRESHOLDS:
            lists, _, _ = run_all(RankingConfig(threshold=th))
            sweep[th] = {sp: m.mean([list_f1(lists[q], q_rel[q]) for q in queries if split_of[q] == sp])
                         for sp in ("dev", "val")}
            sweep[th]["lists"] = lists
        best = max(THRESHOLDS, key=lambda t: (sweep[t]["dev"], -t))

        stages = {
            "R0_retrieval_only": (RankingConfig(), True),
            "R1_eligibility": (RankingConfig(rank_by="retrieval", max_per_company=99, top_n=10), False),
            "R2_feature_ranking": (RankingConfig(threshold=0.0, max_per_company=99), False),
            "R3_threshold_diversity": (RankingConfig(threshold=best), False),
            "R2x_no_technical_feature": (RankingConfig(threshold=0.0, max_per_company=99, weights=Weights(
                technical=0.0, project=0.20 / 0.70, interest=0.20 / 0.70, work_preference=0.15 / 0.70,
                location=0.10 / 0.70, freshness=0.05 / 0.70)), False),
        }
        summary = {}
        for name, (cfg, retr_only) in stages.items():
            lists, lat, extra = run_all(cfg, retr_only)
            met = {}
            for sp in ("dev", "val", "all"):
                qs = {q: lists[q] for q in queries if sp == "all" or split_of[q] == sp}
                sc = score_rankings(qs, q_rel, q_inel)
                viol = [q for q in qs if set(qs[q]) & q_inel[q]]
                sc["hard_violation_rate"] = len(viol) / len(qs)
                unans = [q for q in qs if not has_rel[q]]
                ans = [q for q in qs if has_rel[q]]
                sc["correct_abstention_rate"] = (sum(not qs[q] for q in unans) / len(unans)) if unans else None
                sc["false_abstention_rate"] = (sum(not qs[q] for q in ans) / len(ans)) if ans else None
                sc["mean_list_length"] = sum(len(v) for v in qs.values()) / len(qs)
                met[sp] = sc
            qinfo = {}
            if not retr_only:
                vq = [(q, extra[q].verification) for q in queries]
                qinfo = {"queries_with_verification_items": sum(1 for _, v in vq if v),
                         "verification_items_total": sum(len(v) for _, v in vq),
                         "verification_items_labelled_verify": sum(
                             1 for q, v in vq for x in v if x.job_id in verify_lbl.get(queries[q][0]["key"], set())),
                         "zero_match_categories": {c: sum(1 for q in queries if extra[q].zero_match.value == c and not lists[q])
                                                   for c in {extra[q].zero_match.value for q in queries if not lists[q]}}}
                zm = {queries[q][0]["key"]: extra[q].zero_match.value for q in queries if not lists[q]}
                qinfo["empty_list_categories_by_profile"] = zm
                covs = [x.coverage for q in queries for x in extra[q].recommended]
                qinfo["mean_weight_coverage_of_recommended"] = sum(covs) / len(covs) if covs else None
                unk = {k: 0 for k in ("technical", "project", "interest", "work_preference", "location", "freshness")}
                for q in queries:
                    for x in extra[q].recommended:
                        for k, v in x.features.items():
                            unk[k] += v is None
                n_rec = len(covs) or 1
                qinfo["share_recommended_with_unknown_feature"] = {k: round(v / n_rec, 3) for k, v in unk.items()}
            exp_id = f"rank-{ds}-{name}-{stamp:%Y%m%dT%H%M%SZ}"
            config = {"experiment_id": exp_id, "stage": name, "dataset": f"synthetic-derived/{ds}",
                      "label_source": "derived (0 human-reviewed)", "test_split_used": False,
                      "queries": "natural x3 per profile", "retrieval": "hybrid FTS+semantic RRF",
                      "embedding_model": env["embedding_model"], "embedding_dims": emb.dim,
                      "ranking": cfg.model_dump(), "threshold_selected_on": "dev only (abstention-aware F1)"}
            report = {"config": config, "environment": env, "metrics": met, "latency": latency_summary(lat),
                      "verification_queue": qinfo, "rankings": lists}
            (ROOT / "evaluations/reports" / f"{exp_id}.json").write_text(json.dumps(report, indent=1, default=str), "utf-8")
            if not args.no_db_record:
                s.add(Experiment(config=config, environment=env, metrics={"metrics": met, "latency": report["latency"],
                                                                         "verification_queue": qinfo},
                                 runtime_seconds=sum(lat) / 1000, errors=None))
            summary[name] = (exp_id, met, report["latency"], qinfo)
        if not args.no_db_record:
            s.commit()

    sweep_rows = [{"threshold": t, "dev_f1": sweep[t]["dev"], "val_f1": sweep[t]["val"],
                   "mean_len": sum(len(v) for v in sweep[t]["lists"].values()) / len(queries),
                   "empty_lists": sum(1 for v in sweep[t]["lists"].values() if not v)} for t in THRESHOLDS]
    with (ROOT / "evaluations/reports" / f"rank-{ds}-threshold-sweep-{stamp:%Y%m%dT%H%M%SZ}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0]))
        w.writeheader()
        w.writerows(sweep_rows)
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    cols = ["precision@5", "ndcg@10", "mrr", "ineligible_rate@5", "hard_violation_rate", "mean_list_length",
            "correct_abstention_rate", "false_abstention_rate"]
    out = [f"# Ranking-stage evaluation ({ds}, derived labels, dev+val)", "", f"Selected threshold (dev only): {best}", ""]
    for sp in ("dev", "val", "all"):
        out += [f"## {sp}", "", "| stage | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for n, (_, mm, _, _) in summary.items():
            out.append(f"| {n} | " + " | ".join(fmt(mm[sp][c]) for c in cols) + " |")
        out.append("")
    out += ["## Threshold sweep (full pipeline)", "", "| threshold | dev F1 | val F1 | mean list len | empty lists |", "|---|---|---|---|---|"]
    out += [f"| {r['threshold']:.2f} | {fmt(r['dev_f1'])} | {fmt(r['val_f1'])} | {r['mean_len']:.1f} | {r['empty_lists']} |" for r in sweep_rows]
    out += ["", "## Verification queue / zero-match", ""]
    for n, (_, _, lt, qi) in summary.items():
        if qi:
            out.append(f"- {n}: {json.dumps(qi)}")
    out += ["", "## Latency (ms per query, cold embeddings)", ""] + [
        f"- {n}: p50 {lt['p50_ms']:.0f}, p95 {lt['p95_ms']:.0f}, p99 {lt['p99_ms']:.0f}" for n, (_, _, lt, _) in summary.items()]
    out += ["", "Experiments: " + ", ".join(v[0] for v in summary.values())]
    (ROOT / "evaluations/reports" / f"rank-{ds}-{stamp:%Y%m%dT%H%M%SZ}.md").write_text("\n".join(out), "utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
