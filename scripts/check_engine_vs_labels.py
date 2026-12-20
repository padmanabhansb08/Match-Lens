"""Compare eligibility engine (on EXTRACTED fields from the DB) with derived labels (on ground truth).
Skills are excluded (labels do not model skills), so only hard-rule agreement is measured."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.eligibility.engine import Candidate, JobRequirements, evaluate  # noqa: E402
from app.models.tables import Job  # noqa: E402

profiles = {p["key"]: p for p in json.loads((ROOT / "data/fixtures/profiles.json").read_text("utf-8"))["profiles"]}
labels = list(csv.DictReader((ROOT / "evaluations/datasets/v1/labels.csv").open(encoding="utf-8")))
with Session(create_engine("postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens")) as s:
    jobs = {j.external_id: j for j in s.scalars(select(Job)).all()}
conf = Counter()
bad = []
for r in labels:
    p, j = profiles[r["profile_key"]], jobs[r["job_external_id"]]
    cand = Candidate(graduation_year=p["graduation_year"], country=p["country"], remote_only=p["remote_only"],
                     experience_years=p["experience_years"], skills=set(p["skills"]))
    req = JobRequirements(
        allowed_graduation_years=j.allowed_graduation_years, eligible_countries=j.eligible_countries,
        remote_policy=j.remote_policy, min_experience_years=j.min_experience_years,
        confidence={k: v["confidence"] for k, v in j.field_evidence.items()})
    got = evaluate(cand, req).status.value  # no required_skills passed on purpose
    conf[(r["eligibility"], got)] += 1
    if r["eligibility"] != got:
        bad.append((r["profile_key"], r["job_external_id"], r["eligibility"], got))
for k, v in sorted(conf.items()):
    print(f"label={k[0]:<19} engine={k[1]:<19} n={v}")
print("disagreements:", len(bad))
for b in bad[:12]:
    print(b)
