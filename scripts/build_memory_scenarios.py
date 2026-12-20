"""Hand-written preference-change scenarios (AUTHORED BY THE AI ASSISTANT; synthetic, not user data).
Each scenario: statements (applied in order), expected per-turn outcome class, expected final LIVE
preferences, optional `retain` (preferences that must survive the last turn), probes (job -> verdict),
optional temporal probes (`at_days`) and optional undo expectations.
python scripts/build_memory_scenarios.py -> evaluations/datasets/memory_scenarios_v1.json"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "evaluations" / "datasets" / "memory_scenarios_v1.json"


def P(kind, cat, val, **when):
    return [kind, cat, val, sorted(when.items())]


def J(expect, mode=None, city=None, fams=(), skills=(), at_days=0):
    return {"expect": expect, "work_mode": mode, "city": city, "country": "IN" if city else None,
            "families": list(fams), "skills": list(skills), "at_days": at_days}


REQ_R, PREF_AI = P("require", "work_mode", "remote"), P("prefer", "role_family", "ai")
EXC_BLR_AI = P("exception", "work_mode", "remote", location="Bengaluru", role_family="ai")
S = []


def add(cat, desc, statements, outcomes, final, retain=None, probes=None, undo=None, at_days=0):
    S.append({"id": f"M{len(S) + 1:02d}", "category": cat, "description": desc, "statements": statements,
              "outcomes": outcomes, "final_live": final, "retain": retain or [], "probes": probes or [],
              "undo_last_turn_expect": undo, "final_at_days": at_days})


# ---- basic statements -------------------------------------------------------------------------
add("basic", "hard remote", ["I only want remote internships."], ["applied"], [REQ_R],
    probes=[J("INCLUDE", "remote", fams=["ai"]), J("EXCLUDE", "onsite", fams=["ai"]), J("VERIFY", None)])
add("basic", "soft hybrid", ["I prefer hybrid roles."], ["applied"], [P("prefer", "work_mode", "hybrid")])
add("basic", "prefer AI", ["I want AI roles."], ["applied"], [PREF_AI])
add("basic", "prefer backend", ["I am interested in backend internships."], ["applied"], [P("prefer", "role_family", "backend")])
add("basic", "exclude mobile", ["I don't want mobile roles."], ["applied"], [P("exclude", "role_family", "mobile")],
    probes=[J("EXCLUDE", "remote", fams=["mobile"]), J("INCLUDE", "remote", fams=["ai"])])
add("basic", "hard onsite", ["I only want on-site roles."], ["applied"], [P("require", "work_mode", "onsite")])
add("basic", "hard onsite alias", ["I only want in-office internships."], ["applied"], [P("require", "work_mode", "onsite")])
add("basic", "prefer a city", ["I prefer Hyderabad."], ["applied"], [P("prefer", "location", "Hyderabad")])
# ---- conflicts and replacement ----------------------------------------------------------------
add("conflict", "contradictory hard modes without cue -> ask", ["I only want remote roles.", "I only want hybrid roles."],
    ["applied", "conflict"], [REQ_R], retain=[REQ_R])
add("conflict", "contradictory hard modes with 'actually' -> replace", ["I only want remote roles.",
    "Actually, I only want hybrid roles."], ["applied", "applied"], [P("require", "work_mode", "hybrid")])
add("conflict", "prefer then exclude same family without cue -> ask", ["I want frontend roles.", "I don't want frontend roles."],
    ["applied", "conflict"], [P("prefer", "role_family", "frontend")])
add("conflict", "'no longer want' replaces earlier interest", ["I want frontend roles.", "I no longer want frontend roles."],
    ["applied", "applied"], [P("exclude", "role_family", "frontend")])
add("conflict", "exclude then prefer without cue -> ask", ["I don't want frontend roles.", "I want frontend roles."],
    ["applied", "conflict"], [P("exclude", "role_family", "frontend")])
add("conflict", "exclude then prefer with 'actually' -> replace", ["I don't want frontend roles.",
    "Actually, I want frontend roles."], ["applied", "applied"], [P("prefer", "role_family", "frontend")])
add("conflict", "two soft modes coexist", ["I prefer remote work.", "I prefer hybrid work."], ["applied", "applied"],
    [P("prefer", "work_mode", "hybrid"), P("prefer", "work_mode", "remote")])
add("conflict", "repeating a statement is a no-op", ["I only want remote roles.", "I only want remote roles."],
    ["applied", "noop"], [REQ_R])
# ---- exceptions and scoping -------------------------------------------------------------------
add("exception", "Bengaluru exception for AI under remote-only", ["I only want remote internships.",
    "Actually, Bengaluru is fine for AI roles."], ["applied", "applied"], [REQ_R, EXC_BLR_AI], retain=[REQ_R],
    probes=[J("INCLUDE", "onsite", "Bengaluru", ["ai"]), J("EXCLUDE", "onsite", "Bengaluru", ["frontend"]),
            J("EXCLUDE", "onsite", "Pune", ["ai"]), J("INCLUDE", "remote", None, ["frontend"])])
add("exception", "relocation without family scope", ["I only want remote roles.", "I can relocate to Bengaluru."],
    ["applied", "applied"], [REQ_R, P("exception", "work_mode", "remote", location="Bengaluru")],
    probes=[J("INCLUDE", "onsite", "Bengaluru", ["backend"]), J("EXCLUDE", "onsite", "Pune", ["backend"])])
add("exception", "no remote rule -> conditional location preference", ["Bengaluru is fine for AI roles."], ["applied"],
    [P("prefer", "location", "Bengaluru", role_family="ai")])
add("exception", "duplicate exception is a no-op", ["I only want remote roles.", "Bengaluru is fine for AI roles.",
    "Bengaluru is fine for AI roles."], ["applied", "applied", "noop"], [REQ_R, EXC_BLR_AI])
add("exception", "React-if-AI exception to a frontend exclusion", ["I no longer want frontend roles.",
    "Keep React roles if they involve AI."], ["applied", "applied"],
    [P("exclude", "role_family", "frontend"), P("exception", "role_family", "frontend", role_family="ai", skill="react")],
    probes=[J("INCLUDE", "remote", None, ["ai", "frontend"], ["react"]), J("EXCLUDE", "remote", None, ["frontend"], ["react"]),
            J("EXCLUDE", "remote", None, ["frontend"], ["typescript"])])
add("exception", "exception with nothing to relax is not invented", ["Keep React roles if they involve AI."], ["noop"], [])
add("exception", "two independent exceptions", ["I only want remote roles.", "Bengaluru is fine for AI roles.",
    "Pune is fine for data roles."], ["applied", "applied", "applied"],
    [REQ_R, EXC_BLR_AI, P("exception", "work_mode", "remote", location="Pune", role_family="data")])
add("exception", "skill hint picks the right exclusion", ["I don't want frontend roles.", "I don't want mobile roles.",
    "Keep Kotlin roles if they involve AI."], ["applied", "applied", "applied"],
    [P("exclude", "role_family", "frontend"), P("exclude", "role_family", "mobile"),
     P("exception", "role_family", "mobile", role_family="ai", skill="kotlin")])
# ---- forgetting ---------------------------------------------------------------------------------
add("forget", "forget the Bengaluru exception keeps the rest", ["I only want remote roles.", "Bengaluru is fine for AI roles.",
    "Forget the Bengaluru exception."], ["applied", "applied", "applied"], [REQ_R], retain=[REQ_R],
    probes=[J("EXCLUDE", "onsite", "Bengaluru", ["ai"])])
add("forget", "forgetting the rule retires its exceptions", ["I only want remote roles.", "Bengaluru is fine for AI roles.",
    "Forget my remote preference."], ["applied", "applied", "applied"], [], probes=[J("INCLUDE", "onsite", "Pune", ["ai"])])
add("forget", "forget a family preference", ["I want AI roles.", "Forget my AI preference."], ["applied", "applied"], [])
add("forget", "forget a city preference", ["I prefer Pune.", "Forget the Pune preference."], ["applied", "applied"], [])
add("forget", "forget something that does not exist", ["Forget the Chennai exception."], ["noop"], [])
add("forget", "forget one of two exceptions", ["I only want remote roles.", "Bengaluru is fine for AI roles.",
    "Pune is fine for data roles.", "Forget the Pune exception."], ["applied", "applied", "applied", "applied"],
    [REQ_R, EXC_BLR_AI], retain=[REQ_R, EXC_BLR_AI])
add("forget", "forget an exclusion retires its React exception", ["I no longer want frontend roles.",
    "Keep React roles if they involve AI.", "Forget my frontend exclusion."], ["applied", "applied", "applied"], [])
# ---- temporary ----------------------------------------------------------------------------------
add("temporary", "two-week remote-only is live now", ["For the next 2 weeks I only want remote roles."], ["applied"], [REQ_R],
    probes=[J("EXCLUDE", "onsite", None, ["ai"]), J("INCLUDE", "onsite", None, ["ai"], at_days=15)])
add("temporary", "two-week remote-only has expired later", ["For the next 2 weeks I only want remote roles."], ["applied"], [],
    at_days=15)
add("temporary", "temporary exclusion keeps permanent preference", ["I want AI roles.",
    "For the next 1 month I don't want data roles."], ["applied", "applied"], [PREF_AI, P("exclude", "role_family", "data")],
    retain=[PREF_AI], probes=[J("EXCLUDE", "remote", None, ["data"]), J("INCLUDE", "remote", None, ["data"], at_days=31)])
add("temporary", "temporary preference still conflicts without cue", ["I only want remote roles.",
    "For the next 3 days I only want hybrid roles."], ["applied", "conflict"], [REQ_R])
# ---- retention (unrelated preferences must survive) ----------------------------------------------
BASE3 = ["I only want remote roles.", "I want AI roles.", "I don't want mobile roles."]
B3 = [REQ_R, PREF_AI, P("exclude", "role_family", "mobile")]
add("retention", "replacing the work mode keeps role preferences", BASE3 + ["Actually, I only want hybrid roles."],
    ["applied"] * 4, [P("require", "work_mode", "hybrid"), PREF_AI, P("exclude", "role_family", "mobile")],
    retain=[PREF_AI, P("exclude", "role_family", "mobile")])
add("retention", "adding an exception keeps everything", BASE3 + ["Bengaluru is fine for AI roles."], ["applied"] * 4,
    B3 + [EXC_BLR_AI], retain=B3)
add("retention", "forgetting the AI preference keeps the rest", BASE3 + ["Forget my AI preference."], ["applied"] * 4,
    [REQ_R, P("exclude", "role_family", "mobile")], retain=[REQ_R, P("exclude", "role_family", "mobile")])
add("retention", "a conflicting statement changes nothing", BASE3 + ["I only want onsite roles."],
    ["applied", "applied", "applied", "conflict"], B3, retain=B3)
add("retention", "an unparseable statement changes nothing", BASE3 + ["I love long walks on the beach."],
    ["applied", "applied", "applied", "unparsed"], B3, retain=B3)
add("retention", "a no-op statement changes nothing", BASE3 + ["I want AI roles."], ["applied", "applied", "applied", "noop"],
    B3, retain=B3)
# ---- unparseable / ambiguous --------------------------------------------------------------------
for text in ("The weather is nice today.", "Maybe something with computers?", "I want a good work-life balance.",
             "I like pizza.", "Remote."):
    add("unparsed", f"not a preference: {text}", [text], ["unparsed"], [])
# ---- multi-clause --------------------------------------------------------------------------------
add("multi", "soft remote + relocation", ["I prefer remote work but can relocate to Bengaluru."], ["applied"] * 1,
    [P("prefer", "work_mode", "remote"), P("prefer", "location", "Bengaluru")])
add("multi", "hard remote + family-scoped exception in one sentence",
    ["I only want remote roles but Bengaluru is fine for AI roles."], ["applied"], [REQ_R, EXC_BLR_AI])
add("multi", "two sentences", ["I want AI roles. I don't want mobile roles."], ["applied"],
    [PREF_AI, P("exclude", "role_family", "mobile")])
add("multi", "'also' clause", ["I want AI roles. Also, I don't want mobile roles."], ["applied"],
    [PREF_AI, P("exclude", "role_family", "mobile")])
# ---- undo ------------------------------------------------------------------------------------------
add("undo", "undo an added exception", ["I only want remote roles.", "Bengaluru is fine for AI roles."], ["applied", "applied"],
    [REQ_R, EXC_BLR_AI], undo=[REQ_R])
add("undo", "undo a replacement restores the old rule", ["I only want remote roles.", "Bengaluru is fine for AI roles.",
    "Actually, I only want hybrid roles."], ["applied"] * 3, [P("require", "work_mode", "hybrid")], undo=[REQ_R, EXC_BLR_AI])
add("undo", "undo a forget restores the preference", ["I want AI roles.", "Forget my AI preference."], ["applied", "applied"], [],
    undo=[PREF_AI])
add("undo", "undo skips a conflicted turn (it changed nothing) and reverses the last real change",
    ["I only want remote roles.", "I only want hybrid roles."], ["applied", "conflict"], [REQ_R], undo=[])


# Paraphrases written to sit OUTSIDE the parser's patterns: (prior statements, statement, expected live after).
# Expected = intended meaning. `None` = the right behaviour is to change nothing (ambiguous / not a preference).
PARA = [
    ([], "Remote only please.", [REQ_R]),
    ([], "I'd like to work remotely.", [P("prefer", "work_mode", "remote")]),
    ([], "No frontend work for me.", [P("exclude", "role_family", "frontend")]),
    (["I want frontend roles."], "I'm not into front-end stuff anymore.", [P("exclude", "role_family", "frontend")]),
    ([], "Machine learning internships interest me.", [PREF_AI]),
    ([], "Hybrid would be ideal.", [P("prefer", "work_mode", "hybrid")]),
    ([], "I can't do on-site.", [P("avoid", "work_mode", "onsite")]),
    (["I only want remote roles."], "Bengaluru works for me if it's an AI role.", [REQ_R, EXC_BLR_AI]),
    (["I only want remote roles."], "I'd relocate to Bengaluru for AI work.", [REQ_R, EXC_BLR_AI]),
    (["I only want remote roles.", "Bengaluru is fine for AI roles."], "Scrap the Bengaluru thing.", [REQ_R]),
    ([], "Please stop showing me data science roles.", [P("exclude", "role_family", "data")]),
    ([], "I would love a backend position.", [P("prefer", "role_family", "backend")]),
    ([], "Mobile apps are what I want to build.", [P("prefer", "role_family", "mobile")]),
    ([], "I'm flexible about work mode.", None),
    ([], "I do NOT want remote.", [P("avoid", "work_mode", "remote")]),
    (["I want AI roles."], "Never mind about AI.", []),
    ([], "Only interested in remote or hybrid.", None),            # ambiguous: must not become remote-only
    (["I only want remote roles."], "I prefer remote but hybrid is OK.", [REQ_R]),
    ([], "Backend or AI roles please.", [P("prefer", "role_family", "backend"), PREF_AI]),
    ([], "Anything but frontend.", [P("exclude", "role_family", "frontend")]),
    ([], "I want AI roles, preferably in Bengaluru.", [PREF_AI, P("prefer", "location", "Bengaluru")]),
    ([], "Just remote jobs.", [REQ_R]),
    ([], "Remote work is a must for me.", [REQ_R]),
    ([], "I'm happy with AI or data roles.", [PREF_AI, P("prefer", "role_family", "data")]),
]


def main():
    OUT.with_name("memory_paraphrases_v1.json").write_text(json.dumps({
        "authored_by": "AI assistant (synthetic); written to avoid the parser's own patterns",
        "items": [{"prior": a, "statement": b, "expected_live": c} for a, b, c in PARA]}, indent=1), encoding="utf-8")
    OUT.write_text(json.dumps({"authored_by": "AI assistant (synthetic scenarios, not user data)", "version": "v1",
                               "scenarios": S}, indent=1), encoding="utf-8")
    from collections import Counter
    print(len(S), "scenarios", dict(Counter(s["category"] for s in S)))


if __name__ == "__main__":
    main()
