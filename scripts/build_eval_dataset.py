"""Build the DERIVED evaluation dataset (labels from a documented rubric, not human review).

Usage  : python scripts/build_eval_dataset.py [v1|v2]
Inputs : data/fixtures/synthetic_jobs[_v2].json (jobs + hand-written `truth`), profiles.json
Outputs: evaluations/datasets/<version>/{labels.csv, annotation_candidates.csv, manifest.json}

Relevance rubric (topical fit only, independent of eligibility):
  base = 2 if job family in profile.primary, 1 if in secondary, else 0
         (v2 hybrid jobs list several families: the best-matching main family counts in full; a
          second family counts one level lower)
  overlap = |profile skills ∩ job required skills|
  base>0: +1 when overlap >= 2 (cap 3);  base==0 and overlap>=2: 1 (transferable skills only)
Eligibility rubric: independent re-statement of the rules using ground truth (NOT the engine):
  grad_years / countries mismatch -> INELIGIBLE; remote-only vs onsite/hybrid -> INELIGIBLE;
  remote exceptional / contradictory / missing eligibility info tagged 'missing_eligibility' -> VERIFY;
  min_experience > profile experience -> INELIGIBLE.
recommendable = relevance>=2 AND eligibility==ELIGIBLE AND active AND not a duplicate copy.
Every label has label_source='derived'. None is human-reviewed.
"""
import csv
import hashlib
import json
import random
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
OUT = ROOT / "evaluations" / "datasets" / VERSION
JOBS_FILE = "synthetic_jobs.json" if VERSION == "v1" else f"synthetic_jobs_{VERSION}.json"


def family_base(profile, fam):
    return 2 if fam in profile["primary_families"] else 1 if fam in profile["secondary_families"] else 0


def relevance(profile, job):
    fams = job.get("families") or [job["family"]]
    base = max([family_base(profile, fams[0])] + [max(family_base(profile, f) - 1, 0) for f in fams[1:]])
    overlap = len(set(profile["skills"]) & set(job["truth"]["required_skills"]))
    if base > 0:
        return min(3, base + (1 if overlap >= 2 else 0)), overlap
    return (1 if overlap >= 2 else 0), overlap


def eligibility(profile, job):
    t = job["truth"]
    if t["grad_years"] is not None and profile["graduation_year"] not in t["grad_years"]:
        return "INELIGIBLE", "graduation_year"
    if t["countries"] is not None and profile["country"] not in t["countries"]:
        return "INELIGIBLE", "country"
    if t["min_experience"] is not None and profile["experience_years"] < t["min_experience"]:
        return "INELIGIBLE", "min_experience"
    if profile["remote_only"]:
        pol = t["remote_policy"]
        if pol in ("hybrid", "onsite"):
            return "INELIGIBLE", "remote_policy"
        if pol in (None, "remote_exceptional", "contradictory"):
            return "NEEDS_VERIFICATION", "remote_policy"
    if "missing_eligibility" in job["tags"]:
        return "NEEDS_VERIFICATION", "missing_eligibility"
    return "ELIGIBLE", ""


def main():
    jobs = json.loads((ROOT / "data/fixtures" / JOBS_FILE).read_text(encoding="utf-8"))["jobs"]
    profiles = json.loads((ROOT / "data/fixtures/profiles.json").read_text(encoding="utf-8"))["profiles"]
    rows = []
    for p in profiles:
        for j in jobs:
            rel, overlap = relevance(p, j)
            elig, why = eligibility(p, j)
            dup = j["truth"]["duplicate_of"]
            rec = (rel >= 2 and elig == "ELIGIBLE" and j["truth"]["active"] and dup is None)
            rows.append({"split": p["split"], "profile_key": p["key"], "job_external_id": j["external_id"],
                         "relevance": rel, "skill_overlap": overlap, "eligibility": elig,
                         "eligibility_reason": why, "active": int(j["truth"]["active"]),
                         "duplicate_of": dup or "", "recommendable": int(rec),
                         "label_source": "derived"})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Blank sheet for REAL human review: stratified sample, labels intentionally left empty.
    rng = random.Random(7)
    sample = rng.sample(rows, 200)
    by_job = {j["external_id"]: j for j in jobs}
    with (OUT / "annotation_candidates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["profile_key", "job_external_id", "job_title", "job_text_excerpt",
                    "human_relevance_0_3", "human_eligibility", "annotator", "notes"])
        for r in sample:
            j = by_job[r["job_external_id"]]
            w.writerow([r["profile_key"], r["job_external_id"], j["title"],
                        j["description"][:300].replace("\n", " "), "", "", "", ""])
    manifest = {
        "version": VERSION, "label_source": "derived", "human_reviewed_pairs": 0,
        "profiles": len(profiles), "jobs": len(jobs), "pairs": len(rows),
        "split_profiles": {s: [p["key"] for p in profiles if p["split"] == s]
                           for s in ("dev", "val", "test")},
        "recommendable_pairs": sum(r["recommendable"] for r in rows),
        "labels_sha256": hashlib.sha256((OUT / "labels.csv").read_bytes()).hexdigest(),
        "caveats": ["Labels derive from a rubric over generator ground truth; they test plumbing and "
                    "known failure modes, not real-world relevance.",
                    "Splits are by profile; the job corpus is shared across splits (no per-split "
                    "job leakage control beyond exact-duplicate marking).",
                    "annotation_candidates.csv is unlabelled; human_reviewed_pairs stays 0 until filled."],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("profiles", "jobs", "pairs", "recommendable_pairs")}))


if __name__ == "__main__":
    main()
