import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "evaluations" / "datasets" / "v2"
labels = list(csv.DictReader((D / "labels.csv").open(encoding="utf-8")))
manifest = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
jobs = json.loads((ROOT / "data/fixtures/synthetic_jobs_v2.json").read_text("utf-8"))["jobs"]
profiles = json.loads((ROOT / "data/fixtures/profiles.json").read_text("utf-8"))["profiles"]


def rows(profile):
    return {r["job_external_id"]: r for r in labels if r["profile_key"] == profile}


def test_size_and_honesty():
    assert len(jobs) >= 150 and len(labels) == 10 * len(jobs) == manifest["pairs"]
    assert {r["label_source"] for r in labels} == {"derived"} and manifest["human_reviewed_pairs"] == 0


def test_v2_is_actually_less_templated():
    n = len(jobs)
    assert sum("generic_title" in j["tags"] for j in jobs) / n > 0.25      # titles hide the family
    assert sum("style_para" in j["tags"] for j in jobs) / n > 0.25         # vocabulary-gap descriptions
    assert any("misleading_title" in j["tags"] for j in jobs)
    assert len({j["description"] for j in jobs}) >= len(jobs) - 3          # near-unique texts (dups aside)
    assert any(len(j["families"]) > 1 for j in jobs) and any(j["family"] == "nontech" for j in jobs)


def test_scenarios_carry_over():
    assert rows("ai_2029")["v2-900"]["eligibility"] == "INELIGIBLE"        # grad-year conflict
    assert int(rows("ai_2029")["v2-901"]["relevance"]) >= 2                 # misleading title, AI content
    assert rows("ai_2029")["v2-905"]["recommendable"] == "0"                # expired
    assert sum(int(r["recommendable"]) for r in rows("embedded_hw_2029").values()) == 0


def test_duplicates_never_recommendable_and_nontech_never_relevant():
    for p in profiles:
        r_all = rows(p["key"])
        for j in jobs:
            r = r_all[j["external_id"]]
            if j["truth"]["duplicate_of"]:
                assert r["recommendable"] == "0"
            if j["family"] == "nontech":
                assert int(r["relevance"]) <= 1


def test_hybrid_rubric_second_family_counts_one_level_lower(monkeypatch):
    import importlib.util
    import sys

    monkeypatch.setattr(sys, "argv", ["build_eval_dataset.py", "v2"])
    spec = importlib.util.spec_from_file_location("bed", ROOT / "scripts" / "build_eval_dataset.py")
    bed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bed)
    prof = {"primary_families": ["ai"], "secondary_families": [], "skills": []}
    job = {"family": "backend", "families": ["backend", "ai"], "truth": {"required_skills": []}}
    assert bed.relevance(prof, job)[0] == 1                      # second family: 2 - 1
    assert bed.relevance(prof, {**job, "families": ["ai"], "family": "ai"})[0] == 2
    assert bed.relevance(prof, {**job, "families": ["backend"]})[0] == 0


def test_every_grade_present():
    assert Counter(int(r["relevance"]) for r in labels).keys() == {0, 1, 2, 3}
