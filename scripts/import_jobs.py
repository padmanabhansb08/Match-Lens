"""CLI: import jobs from a CSV/JSON file into the database.
  python scripts/import_jobs.py data/fixtures/synthetic_jobs.json --source synthetic-dev --synthetic
Run from backend/ with the venv. Prints import statistics."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.ingestion.importer import import_jobs, parse_csv, parse_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--source", required=True)
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--url", default="postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens")
a = ap.parse_args()
text = Path(a.file).read_text(encoding="utf-8")
kind = "csv" if a.file.endswith(".csv") else "json"
records = parse_csv(text) if kind == "csv" else parse_json(text)
with Session(create_engine(a.url)) as s, s.begin():
    st = import_jobs(s, source_name=a.source, kind="synthetic" if a.synthetic else kind,
                     records=records, synthetic=a.synthetic)
print(f"created={st.created} updated={st.updated} unchanged={st.unchanged} rejected={st.rejected} "
      f"duplicates_linked={st.duplicates_linked} duplicate_candidates={len(st.duplicate_candidates)}")
for e in st.errors:
    print("ERROR", e)
