import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "evaluations" / "datasets" / "v1"
labels = list(csv.DictReader((D / "labels.csv").open(encoding="utf-8")))
manifest = json.loads((D / "manifest.json").read_text(encoding="utf-8"))
profiles = json.loads((ROOT / "data/fixtures/profiles.json").read_text("utf-8"))["profiles"]
jobs = json.loads((ROOT / "data/fixtures/synthetic_jobs.json").read_text("utf-8"))["jobs"]


def rows(profile):
    return {r["job_external_id"]: r for r in labels if r["profile_key"] == profile}


def test_sizes_and_full_cross_product():
    assert len(profiles) >= 10 and len(jobs) >= 100
    assert len(labels) == len(profiles) * len(jobs) == manifest["pairs"]


def test_nothing_is_claimed_human_reviewed():
    assert {r["label_source"] for r in labels} == {"derived"}
    assert manifest["human_reviewed_pairs"] == 0
    sheet = list(csv.DictReader((D / "annotation_candidates.csv").open(encoding="utf-8")))
    assert len(sheet) == 200 and all(not r["human_relevance_0_3"] for r in sheet)


def test_profile_splits_are_disjoint_and_complete():
    sp = manifest["split_profiles"]
    flat = [k for v in sp.values() for k in v]
    assert len(flat) == len(set(flat)) == len(profiles)
    assert all(sp[s] for s in ("dev", "val", "test"))


def test_value_domains():
    assert {int(r["relevance"]) for r in labels} <= {0, 1, 2, 3}
    assert {r["eligibility"] for r in labels} <= {"ELIGIBLE", "INELIGIBLE", "NEEDS_VERIFICATION"}


def test_scenario_a_eligibility_overrides_similarity():
    r = rows("ai_2029")["syn-0900"]  # perfect AI skills, job accepts only 2027 grads
    assert int(r["relevance"]) == 3 and r["eligibility"] == "INELIGIBLE" and r["recommendable"] == "0"
    assert rows("us_ai_2027")["syn-0900"]["eligibility"] == "ELIGIBLE"


def test_scenario_b_semantic_only_job_is_relevant_to_ai_profile():
    assert int(rows("ai_2029")["syn-0901"]["relevance"]) >= 2


def test_scenario_e_zero_match_profile():
    assert sum(int(r["recommendable"]) for r in rows("embedded_hw_2029").values()) == 0


def test_expired_and_duplicates_never_recommendable():
    for p in profiles:
        r = rows(p["key"])
        assert r["syn-0906"]["recommendable"] == "0"
        assert r["syn-0909"]["recommendable"] == "0" and r["syn-0910"]["recommendable"] == "0"


def test_remote_only_profile_policy_handling():
    r = rows("ai_remote_only_2029")
    assert r["syn-0902"]["eligibility"] == "NEEDS_VERIFICATION"   # remote only as an exception
    assert r["syn-0905"]["eligibility"] == "NEEDS_VERIFICATION"   # contradictory text


def test_build_is_deterministic(tmp_path):
    before = (D / "labels.csv").read_bytes()
    subprocess.run([sys.executable, str(ROOT / "scripts/build_eval_dataset.py")], check=True,
                   capture_output=True)
    assert (D / "labels.csv").read_bytes() == before


def test_label_distribution_has_all_grades():
    assert Counter(int(r["relevance"]) for r in labels).keys() == {0, 1, 2, 3}
