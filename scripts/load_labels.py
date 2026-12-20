"""Load evaluations/datasets/v1 labels into evaluation_datasets / evaluation_labels (dev DB).
Idempotent: skips if the dataset version already has labels. Requires jobs to be imported first."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from sqlalchemy import create_engine, func, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.models.tables import EvaluationDataset, EvaluationLabel, Job  # noqa: E402

url = sys.argv[1] if len(sys.argv) > 1 else "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens"
rows = list(csv.DictReader((ROOT / "evaluations/datasets/v1/labels.csv").open(encoding="utf-8")))
with Session(create_engine(url)) as s, s.begin():
    ids = dict(s.execute(select(Job.external_id, Job.id)).all())
    made = 0
    for split in ("dev", "val", "test"):
        ds = s.scalars(select(EvaluationDataset).filter_by(name="synthetic-derived", version="v1",
                                                           split=split)).first()
        if ds is None:
            ds = EvaluationDataset(name="synthetic-derived", version="v1", split=split)
            s.add(ds)
            s.flush()
        if s.scalar(select(func.count()).select_from(EvaluationLabel).where(EvaluationLabel.dataset_id == ds.id)):
            continue
        for r in rows:
            if r["split"] == split:
                s.add(EvaluationLabel(dataset_id=ds.id, profile_key=r["profile_key"], job_id=ids[r["job_external_id"]],
                                      relevance=int(r["relevance"]), eligibility=r["eligibility"],
                                      label_source="derived"))
                made += 1
print("labels inserted:", made)
