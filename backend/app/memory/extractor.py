"""Rule-based preference parser: statement -> typed intents. Deliberately narrow: anything it cannot
parse is returned as `unparsed` and changes nothing (never guess). An LLM extractor would emit the same
Intent objects and go through the same reducer."""
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from app.ingestion.normalize import LOCATIONS
from app.memory.model import AddException, AllowLocation, Intent, Remove, SetPref
from app.memory.taxonomy import FAMILY_ALIASES, MODE_ALIASES

CUES = re.compile(r"\b(actually|instead|no longer|not anymore|changed my mind|rather than|switch(ed)? to)\b")
CITY = "|".join(sorted({re.escape(k) for k in LOCATIONS}, key=len, reverse=True))
FAM_RE = "|".join(sorted({re.escape(a) for al in FAMILY_ALIASES.values() for a in al}, key=len, reverse=True))
MODE_RE = "|".join(sorted({re.escape(a) for al in MODE_ALIASES.values() for a in al}, key=len, reverse=True))
SKILLS = ["react", "typescript", "javascript", "next.js", "kotlin", "swift", "flutter", "pandas", "pytorch",
          "django", "fastapi"]
SKILL_RE = "|".join(re.escape(s) for s in SKILLS)
DUR = re.compile(r"for the next (\d+) (day|week|month)s?")


@dataclass
class Parsed:
    intents: list[tuple[str, Intent]] = field(default_factory=list)     # (clause, intent)
    unparsed: list[str] = field(default_factory=list)


def _family(token: str) -> str | None:
    t = token.lower().strip()
    for fam, aliases in FAMILY_ALIASES.items():
        if t in aliases:
            return fam
    return None


def _mode(token: str) -> str | None:
    t = token.lower().strip()
    for m, aliases in MODE_ALIASES.items():
        if t in aliases:
            return m
    return None


def _city(token: str) -> str:
    return LOCATIONS[token.lower()][0]


def _expiry(clause: str, now: datetime) -> datetime | None:
    m = DUR.search(clause)
    if not m:
        return None
    n, unit = int(m.group(1)), m.group(2)
    return now + timedelta(days=n * {"day": 1, "week": 7, "month": 30}[unit])


ALIAS_RE = re.compile(rf"(?<![a-z0-9])(?:{CITY}|{FAM_RE}|{MODE_RE})(?![a-z0-9])")
LIST_RE = re.compile(rf"(?<![a-z0-9])(?:{MODE_RE}|{FAM_RE})(?![a-z0-9])\s*(?:,|\bor\b|\band\b)\s*(?:and\s+|or\s+)?(?:{MODE_RE}|{FAM_RE})(?![a-z0-9])")


def _finish(c: str, m: "re.Match[str]", intent: Intent) -> Intent | None:
    """Safety guard: refuse a half-understood clause rather than apply part of it. If the clause names
    another city / role family / work mode outside the matched span (e.g. 'AI roles, preferably in
    Bengaluru'), the parse is incomplete -> return None (the caller reports it as unparsed)."""
    rest = c[:m.start()] + " " + c[m.end():]
    return None if ALIAS_RE.search(rest) else intent


def parse_clause(clause: str, now: datetime) -> Intent | None:
    c = clause.lower().strip(" .!,")
    cue = bool(CUES.search(c))
    c = re.sub(r"^(actually|well|ok|okay|also|and|but|so),? ", "", c)
    exp = _expiry(c, now)
    c = DUR.sub("", c).strip(" ,")
    if LIST_RE.search(c):      # 'remote or hybrid', 'AI and data': lists are not supported -> never guess
        return None

    m = re.search(rf"(?:forget|remove|drop|delete)\s+(?:the\s+|my\s+|that\s+)?({CITY})\s+exception", c)
    if m:
        return _finish(c, m, Remove(kind="exception", when_has={"location": _city(m.group(1))}))
    m = re.search(rf"(?:forget|remove|drop|delete)\s+(?:the\s+|my\s+|that\s+)?({SKILL_RE})\s+exception", c)
    if m:
        return _finish(c, m, Remove(kind="exception", when_has={"skill": m.group(1)}))
    m = re.search(rf"(?:forget|remove|drop|delete)\s+(?:the\s+|my\s+|that\s+)?({MODE_RE})\s+(?:preference|requirement|rule)", c)
    if m and _mode(m.group(1)):
        return _finish(c, m, Remove(category="work_mode", value=_mode(m.group(1))))
    m = re.search(rf"(?:forget|remove|drop|delete)\s+(?:the\s+|my\s+|that\s+)?({FAM_RE})\s+(?:preference|rule|exclusion)", c)
    if m and _family(m.group(1)):
        return _finish(c, m, Remove(category="role_family", value=_family(m.group(1))))
    m = re.search(rf"(?:forget|remove|drop|delete)\s+(?:the\s+|my\s+|that\s+)?({CITY})\s+(?:preference|rule)", c)
    if m:
        return _finish(c, m, Remove(category="location", value=_city(m.group(1))))

    m = re.search(rf"keep\s+({SKILL_RE})\s+(?:roles|jobs|internships)\s+if\s+they\s+(?:involve|use|include|are about)\s+({FAM_RE})", c)
    if m and _family(m.group(2)):
        return _finish(c, m, AddException("role_family", {"skill": m.group(1), "role_family": _family(m.group(2))}))

    m = re.search(rf"({CITY})\s+is\s+(?:fine|ok|okay|acceptable|good)(?:\s+for\s+(?:({FAM_RE})\s+)?(?:roles|jobs|internships))?", c)
    if m:
        return _finish(c, m, AllowLocation(_city(m.group(1)), _family(m.group(2)) if m.group(2) else None, cue))
    m = re.search(rf"can\s+relocate\s+to\s+({CITY})(?:\s+for\s+(?:({FAM_RE})\s+)?(?:roles|jobs|internships))?", c)
    if m:
        return _finish(c, m, AllowLocation(_city(m.group(1)), _family(m.group(2)) if m.group(2) else None, cue))

    m = re.search(rf"(?:no longer want|don'?t want|do not want|not interested in|no more|exclude|avoid)\s+({FAM_RE})\s*(?:roles|jobs|internships|work)?", c)
    if m and _family(m.group(1)):
        kind = "avoid" if m.group(0).startswith("avoid") else "exclude"
        return _finish(c, m, SetPref(kind, "role_family", _family(m.group(1)), cue or "no longer" in c, exp))
    m = re.search(rf"(?:no longer want|don'?t want|do not want|no more|exclude)\s+({MODE_RE})\s*(?:roles|jobs|internships|work)?", c)
    if m and _mode(m.group(1)):
        return _finish(c, m, SetPref("avoid", "work_mode", _mode(m.group(1)), cue, exp))

    m = re.search(rf"only\s+(?:want\s+|interested in\s+|looking for\s+)?({MODE_RE})", c) or \
        re.search(rf"i\s+(?:just\s+)?(?:only\s+)?want\s+only\s+({MODE_RE})", c) or \
        re.search(rf"(?:must|have to|need to)\s+(?:be\s+)?({MODE_RE})", c)
    if m and _mode(m.group(1)):
        return _finish(c, m, SetPref("require", "work_mode", _mode(m.group(1)), cue, exp))
    m = re.search(rf"(?:i\s+)?(?:prefer|like|love|want)\s+(?:to\s+work\s+)?({MODE_RE})(?:\s+(?:work|roles|jobs|internships))?", c)
    if m and _mode(m.group(1)):
        return _finish(c, m, SetPref("prefer", "work_mode", _mode(m.group(1)), cue, exp))
    m = re.search(rf"(?:i\s+)?(?:want|prefer|am interested in|i'm interested in|looking for|love)\s+(?:an?\s+)?({FAM_RE})\s*(?:roles|jobs|internships|work|engineering)?", c)
    if m and _family(m.group(1)):
        return _finish(c, m, SetPref("prefer", "role_family", _family(m.group(1)), cue, exp))
    m = re.search(rf"(?:prefer|like|want)\s+(?:to\s+be\s+in\s+|to\s+work\s+in\s+|)({CITY})", c)
    if m:
        return _finish(c, m, SetPref("prefer", "location", _city(m.group(1)), cue, exp))
    return None


def parse(statement: str, now: datetime) -> Parsed:
    out = Parsed()
    for clause in re.split(r"[.;!]\s+|\s+but\s+|\s+and also\s+", statement.strip()):
        if not clause.strip(" .!"):
            continue
        intent = parse_clause(clause, now)
        if intent is None:
            out.unparsed.append(clause.strip())
        else:
            out.intents.append((clause.strip(), intent))
    return out
