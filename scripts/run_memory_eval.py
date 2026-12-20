"""Evaluate preference memory on the hand-written scenarios + the role taxonomy on dataset v2.
Deterministic (no LLM, no DB needed except to record the experiment). Scenarios and keyword rules were
written by the same author: this measures behaviour against the author's intent, not user behaviour.
  python scripts/run_memory_eval.py [--no-db-record]"""
import argparse
import json
import platform
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.memory import model as M  # noqa: E402
from app.memory.engine import Turn, say, undo_turn  # noqa: E402
from app.memory.taxonomy import classify_families  # noqa: E402

NOW = datetime(2026, 12, 20, tzinfo=UTC)


def live_set(prefs, at):
    return sorted(json.dumps([p.kind, p.category, p.value, sorted(p.when.items())]) for p in prefs if p.live(at))


def key(x):
    return json.dumps([x[0], x[1], x[2], [list(i) for i in x[3]]])


def outcome(t: Turn) -> str:
    if t.changes:
        return "applied"
    if t.conflicts:
        return "conflict"
    if t.noops:
        return "noop"
    return "unparsed"


def run_scenario(sc):
    prefs, turns, outs = [], [], []
    for st in sc["statements"]:
        prefs, t = say(prefs, st, NOW)
        turns.append(t)
        outs.append(outcome(t))
    at = NOW + timedelta(days=sc["final_at_days"])
    want = sorted(key(x) for x in sc["final_live"])
    res = {"id": sc["id"], "category": sc["category"], "outcomes_ok": outs == sc["outcomes"], "outs": outs,
           "final_ok": live_set(prefs, at) == want}
    if not res["final_ok"]:
        res["got"], res["want"] = live_set(prefs, at), want
    if sc["retain"]:
        have = set(live_set(prefs, at))
        kept = [key(x) in have for x in sc["retain"]]
        res["retained"], res["retain_total"] = sum(kept), len(kept)
    probe_ok = []
    for pr in sc["probes"]:
        attrs = M.JobAttrs(city=pr["city"], country=pr["country"], work_mode=pr["work_mode"],
                           families=pr["families"], skills=pr["skills"])
        v = M.evaluate(prefs, attrs, NOW + timedelta(days=pr["at_days"]))
        probe_ok.append(v.decision == pr["expect"])
    res["probes_ok"], res["probes_total"] = sum(probe_ok), len(probe_ok)
    if sc["undo_last_turn_expect"] is not None:
        last = next((t for t in reversed(turns) if t.changes), None)
        after = undo_turn(prefs, last) if last else prefs
        res["undo_ok"] = live_set(after, NOW) == sorted(key(x) for x in sc["undo_last_turn_expect"])
    res["pass"] = (res["outcomes_ok"] and res["final_ok"] and res.get("retained", 0) == res.get("retain_total", 0)
                   and res["probes_ok"] == res["probes_total"] and res.get("undo_ok", True))
    return res


def taxonomy_eval():
    jobs = json.loads((ROOT / "data/fixtures/synthetic_jobs_v2.json").read_text("utf-8"))["jobs"]
    n = prim = overlap = 0
    errs, by = [], defaultdict(lambda: [0, 0])
    for j in jobs:
        if j["truth"]["duplicate_of"]:
            continue
        pred = classify_families(j["title"], j["description"], j["truth"]["required_skills"])
        truth = j["families"]
        n += 1
        ok = pred[0] == truth[0]
        prim += ok
        overlap += bool(set(pred) & set(truth))
        by[truth[0]][0] += 1
        by[truth[0]][1] += ok
        if not ok:
            errs.append({"id": j["external_id"], "title": j["title"], "truth": truth, "pred": pred,
                         "tags": j["tags"]})
    return {"n": n, "primary_family_accuracy": prim / n, "any_overlap_rate": overlap / n,
            "by_true_family": {k: {"n": v[0], "accuracy": v[1] / v[0]} for k, v in by.items()},
            "errors": errs[:25], "n_errors": len(errs)}


def paraphrase_eval():
    items = json.loads((ROOT / "evaluations/datasets/memory_paraphrases_v1.json").read_text("utf-8"))["items"]
    rows, tally = [], Counter()
    for it in items:
        prefs = []
        for st in it["prior"]:
            prefs, _ = say(prefs, st, NOW)
        before = live_set(prefs, NOW)
        prefs, t = say(prefs, it["statement"], NOW)
        got = live_set(prefs, NOW)
        want = before if it["expected_live"] is None else sorted(key(x) for x in it["expected_live"])
        changed = got != before
        verdict = "correct" if got == want else ("unparsed_or_unchanged" if not changed else "WRONG_PARSE")
        tally[verdict] += 1
        rows.append({"statement": it["statement"], "verdict": verdict, "unparsed": t.unparsed})
    n = len(items)
    return {"n": n, **{k: tally[k] for k in ("correct", "unparsed_or_unchanged", "WRONG_PARSE")},
            "correct_rate": tally["correct"] / n, "wrong_parse_rate": tally["WRONG_PARSE"] / n, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-db-record", action="store_true")
    a = ap.parse_args()
    data = json.loads((ROOT / "evaluations/datasets/memory_scenarios_v1.json").read_text("utf-8"))
    results = [run_scenario(s) for s in data["scenarios"]]
    bycat = defaultdict(lambda: [0, 0])
    for r in results:
        bycat[r["category"]][0] += 1
        bycat[r["category"]][1] += r["pass"]
    ret = [(r["retained"], r["retain_total"]) for r in results if "retained" in r]
    probes = [(r["probes_ok"], r["probes_total"]) for r in results if r["probes_total"]]
    conflicts = [r for r in results if "conflict" in r["outs"]]
    report = {
        "config": {"scenarios": len(results), "authored_by": data["authored_by"], "llm": None,
                   "label_source": "author-intent (not human-reviewed)", "python": platform.python_version()},
        "scenario_pass_rate": sum(r["pass"] for r in results) / len(results),
        "final_state_exact_match_rate": sum(r["final_ok"] for r in results) / len(results),
        "per_turn_outcome_accuracy": sum(r["outcomes_ok"] for r in results) / len(results),
        "preference_retention_rate": sum(a_ for a_, _ in ret) / sum(b for _, b in ret),
        "retention_scenarios": len(ret),
        "probe_verdict_accuracy": sum(a_ for a_, _ in probes) / sum(b for _, b in probes),
        "probes": sum(b for _, b in probes),
        "contradiction_handling": {"scenarios_with_conflict": len(conflicts),
                                   "state_unchanged_or_as_expected": sum(r["final_ok"] for r in conflicts)},
        "by_category": {k: {"n": v[0], "passed": v[1]} for k, v in bycat.items()},
        "failures": [r for r in results if not r["pass"]],
        "paraphrase_robustness": paraphrase_eval(),
        "taxonomy_v2": taxonomy_eval()}
    out = ROOT / "evaluations/reports" / f"memory-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps(report, indent=1), "utf-8")
    if not a.no_db_record:
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.models.tables import Experiment
        with Session(create_engine("postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens")) as s, s.begin():
            s.add(Experiment(config=report["config"], environment={"python": platform.python_version()},
                             metrics={k: v for k, v in report.items() if k != "config"}))
    print(json.dumps({k: v for k, v in report.items() if k not in ("taxonomy_v2", "failures", "by_category")}, indent=1))
    for r in report["paraphrase_robustness"]["rows"]:
        print(f"  [{r['verdict']:<22}] {r['statement']}")
    t = report["taxonomy_v2"]
    print("TAXONOMY", json.dumps({k: t[k] for k in ("n", "primary_family_accuracy", "any_overlap_rate", "n_errors", "by_true_family")}, indent=1))
    for e in t["errors"][:12]:
        print(" ", e)


if __name__ == "__main__":
    main()
