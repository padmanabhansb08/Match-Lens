from datetime import UTC, datetime, timedelta

import pytest

from app.memory import model as M
from app.memory.engine import say
from app.memory.extractor import parse
from app.memory.taxonomy import classify_families

NOW = datetime(2026, 12, 20, tzinfo=UTC)


def dialogue(*statements, prefs=None):
    prefs = prefs or []
    turns = []
    for s in statements:
        prefs, t = say(prefs, s, NOW)
        turns.append(t)
    return prefs, turns


def live(prefs, now=NOW):
    return sorted((p.kind, p.category, p.value, tuple(sorted(p.when.items()))) for p in prefs if p.live(now))


BLR_AI_ONSITE = M.JobAttrs(city="Bengaluru", country="IN", work_mode="onsite", families=["ai"])
BLR_FE_ONSITE = M.JobAttrs(city="Bengaluru", country="IN", work_mode="onsite", families=["frontend"])
REMOTE_AI = M.JobAttrs(work_mode="remote", families=["ai"])
PUNE_AI_ONSITE = M.JobAttrs(city="Pune", country="IN", work_mode="onsite", families=["ai"])


# ---------------- the five spec statements, in order ----------------
def test_spec_dialogue_end_to_end():
    p, t = dialogue("I only want remote internships.")
    assert live(p) == [("require", "work_mode", "remote", ())]
    assert M.evaluate(p, BLR_AI_ONSITE, NOW).decision == "EXCLUDE"
    assert M.evaluate(p, REMOTE_AI, NOW).decision == "INCLUDE"

    p, _ = dialogue("Actually, Bengaluru is fine for AI roles.", prefs=p)
    assert ("exception", "work_mode", "remote", (("location", "Bengaluru"), ("role_family", "ai"))) in live(p)
    assert M.evaluate(p, BLR_AI_ONSITE, NOW).decision == "INCLUDE"        # scenario C
    assert M.evaluate(p, BLR_FE_ONSITE, NOW).decision == "EXCLUDE"        # exception is scoped to AI
    assert M.evaluate(p, PUNE_AI_ONSITE, NOW).decision == "EXCLUDE"       # and to Bengaluru
    assert ("require", "work_mode", "remote", ()) in live(p)               # unrelated pref preserved

    p, _ = dialogue("I no longer want frontend roles.", prefs=p)
    assert ("exclude", "role_family", "frontend", ()) in live(p)
    fe_remote = M.JobAttrs(work_mode="remote", families=["frontend"])
    assert M.evaluate(p, fe_remote, NOW).decision == "EXCLUDE"

    p, _ = dialogue("Keep React roles if they involve AI.", prefs=p)
    ai_react = M.JobAttrs(work_mode="remote", families=["ai", "frontend"], skills=["react"])
    assert M.evaluate(p, ai_react, NOW).decision == "INCLUDE"
    assert M.evaluate(p, fe_remote, NOW).decision == "EXCLUDE"            # plain frontend still excluded
    assert M.evaluate(p, M.JobAttrs(work_mode="remote", families=["frontend"], skills=["react"]), NOW
                      ).decision == "EXCLUDE"                             # react without AI is not excused

    before = live(p)
    p, _ = dialogue("Forget the Bengaluru exception.", prefs=p)
    after = live(p)
    assert ("exception", "work_mode", "remote", (("location", "Bengaluru"), ("role_family", "ai"))) not in after
    assert M.evaluate(p, BLR_AI_ONSITE, NOW).decision == "EXCLUDE"
    # every other preference is retained
    assert set(before) - set(after) == {("exception", "work_mode", "remote",
                                         (("location", "Bengaluru"), ("role_family", "ai")))}


def test_conflict_without_cue_asks_instead_of_overwriting():
    p, _ = dialogue("I only want remote internships.")
    p2, t = dialogue("I only want hybrid roles.", prefs=p)
    assert live(p2) == live(p) and t[0].conflicts and "conflicts" in t[0].conflicts[0].message


def test_conflict_with_cue_replaces_and_retires_exceptions():
    p, _ = dialogue("I only want remote internships.", "Bengaluru is fine for AI roles.")
    p, t = dialogue("Actually, I only want hybrid roles.", prefs=p)
    assert live(p) == [("require", "work_mode", "hybrid", ())]       # old require AND its exception gone
    assert any(c.op == "cascade_deactivate" for c in t[0].changes)


def test_duplicate_statement_is_a_noop():
    p, _ = dialogue("I only want remote internships.")
    p2, t = dialogue("I only want remote internships.", prefs=p)
    assert len(p2) == len(p) and t[0].noops


def test_without_remote_rule_a_location_is_just_a_conditional_preference():
    p, _ = dialogue("Bengaluru is fine for AI roles.")
    assert live(p) == [("prefer", "location", "Bengaluru", (("role_family", "ai"),))]


def test_exception_for_nothing_is_rejected_not_invented():
    p, t = dialogue("Keep React roles if they involve AI.")
    assert p == [] and t[0].noops


def test_forget_requires_a_match_and_is_bounded():
    p, t = dialogue("Forget the Pune exception.")
    assert p == [] and t[0].noops
    p, _ = dialogue("I prefer remote work.")
    p, _ = dialogue("Forget my remote preference.", prefs=p)
    assert live(p) == [] and any(not x.active for x in p)             # kept for history, inactive


def test_temporary_preference_expires():
    p, _ = dialogue("For the next 2 weeks I only want remote roles.")
    assert p[0].expires_at == NOW + timedelta(days=14)
    assert M.evaluate(p, BLR_AI_ONSITE, NOW).decision == "EXCLUDE"
    assert M.evaluate(p, BLR_AI_ONSITE, NOW + timedelta(days=15)).decision == "INCLUDE"


def test_unknown_attribute_means_verify_not_exclude():
    p, _ = dialogue("I only want remote internships.")
    assert M.evaluate(p, M.JobAttrs(families=["ai"]), NOW).decision == "VERIFY"
    assert M.evaluate(p, M.JobAttrs(work_mode="remote_exceptional"), NOW).decision == "EXCLUDE"


def test_unparseable_statement_changes_nothing():
    p, t = dialogue("The weather is lovely and I enjoy hiking.")
    assert p == [] and t[0].unparsed


def test_exclusion_beats_preference_only_with_replacement_cue():
    p, _ = dialogue("I want frontend roles.")
    p2, t = dialogue("I don't want frontend roles.", prefs=p)
    assert t[0].conflicts and live(p2) == live(p)
    p3, _ = dialogue("I no longer want frontend roles.", prefs=p)
    assert live(p3) == [("exclude", "role_family", "frontend", ())]


def test_soft_preferences_are_reported_not_enforced():
    p, _ = dialogue("I prefer remote work.", "I want AI roles.")
    v = M.evaluate(p, REMOTE_AI, NOW)
    assert v.decision == "INCLUDE" and set(v.matched_prefer) == {"work_mode=remote", "role_family=ai"}
    assert M.evaluate(p, BLR_FE_ONSITE, NOW).decision == "INCLUDE"


def test_multi_clause_statement():
    p, _ = dialogue("I prefer remote work but can relocate to Bengaluru.")
    assert ("prefer", "work_mode", "remote", ()) in live(p) and ("prefer", "location", "Bengaluru", ()) in live(p)


def test_parse_is_total_on_garbage():
    for s in ["", "   ", "???", "remote remote remote", "only"]:
        parse(s, NOW)


# ---------------- taxonomy ----------------
@pytest.mark.parametrize("title,desc,skills,expected", [
    ("AI Engineering Intern", "Build assistants powered by large language models and retrieval pipelines", [], "ai"),
    ("Software Engineering Intern", "Design REST APIs, model data in PostgreSQL and tune slow queries", [], "backend"),
    ("Web Developer Intern", "Build accessible interfaces with React and TypeScript components", ["react"], "frontend"),
    ("Growth Marketing Intern", "Plan social campaigns, write blog posts, coordinate onboarding calls", [],
     "nontech"),
    ("Intern", "Nothing in particular.", [], "general"),
])
def test_taxonomy_primary_family(title, desc, skills, expected):
    assert classify_families(title, desc, skills)[0] == expected


# ---------------- regressions found by the paraphrase evaluation (F004) ----------------
@pytest.mark.parametrize("statement", [
    "Only interested in remote or hybrid.",          # used to become require remote (hybrid silently dropped)
    "I want AI roles, preferably in Bengaluru.",     # used to keep AI and silently drop Bengaluru
    "I'm happy with AI or data roles.",
])
def test_half_understood_statements_change_nothing(statement):
    p, t = dialogue(statement)
    assert p == [] and t[0].unparsed


def test_preferring_what_is_already_required_is_a_noop():
    p, _ = dialogue("I only want remote roles.")
    p2, t = dialogue("I prefer remote but hybrid is OK.", prefs=p)
    assert live(p2) == live(p) and t[0].noops
