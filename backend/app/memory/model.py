"""Versioned preference memory: a pure state machine (no DB, no LLM).

Kinds
  require   hard "only X"             (e.g. work_mode=remote)         violated -> job EXCLUDED
  exclude   hard "never X"            (e.g. role_family=frontend)     matched  -> job EXCLUDED
  prefer    soft "I like X"           matched -> noted (ranking input)
  avoid     soft "I'd rather not X"   matched -> noted
  exception relaxes a require/exclude for jobs matching `when`
            (category/value = what it relaxes, e.g. work_mode / remote)

An LLM may later *propose* intents; only this reducer changes state, and every change is recorded as
before/after pairs so a whole change set can be undone.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Kind = Literal["require", "prefer", "avoid", "exclude", "exception"]
HARD = ("require", "exclude")
CATEGORIES = ("work_mode", "location", "role_family", "skill")


class Pref(BaseModel):
    id: int | None = None
    kind: Kind
    category: str
    value: str
    when: dict[str, str] = Field(default_factory=dict)      # all must hold for the pref to apply
    active: bool = True
    expires_at: datetime | None = None
    source_statement: str | None = None
    confidence: float = 1.0
    version: int = 1

    def live(self, now: datetime) -> bool:
        return self.active and (self.expires_at is None or self.expires_at > now)

    def key(self) -> tuple:
        return (self.kind, self.category, self.value.lower(), tuple(sorted(self.when.items())))


@dataclass
class JobAttrs:
    city: str | None = None
    country: str | None = None
    work_mode: str | None = None          # remote | hybrid | onsite | remote_exceptional | None
    families: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)


# ---- intents (what a parser / LLM may propose) --------------------------------------------------
@dataclass
class SetPref:
    kind: Kind
    category: str
    value: str
    replace_cue: bool = False
    expires_at: datetime | None = None


@dataclass
class AllowLocation:
    city: str
    family: str | None = None
    replace_cue: bool = False


@dataclass
class AddException:
    relaxes_category: str
    when: dict[str, str]
    relaxes_value: str | None = None      # None = infer from active exclusions


@dataclass
class Remove:
    category: str | None = None
    value: str | None = None
    kind: str | None = None
    when_has: dict[str, str] = field(default_factory=dict)


Intent = SetPref | AllowLocation | AddException | Remove


@dataclass
class Change:
    op: str                                # add | deactivate | cascade_deactivate | reactivate
    before: dict | None
    after: dict | None
    reason: str


@dataclass
class Conflict:
    message: str
    existing: list[dict]


@dataclass
class ApplyResult:
    prefs: list[Pref]
    changes: list[Change] = field(default_factory=list)
    conflict: Conflict | None = None
    noop: str | None = None


def _match(job: JobAttrs, category: str, value: str) -> bool | None:
    """True/False, or None when the job does not state the attribute."""
    v = value.lower()
    if category == "work_mode":
        return None if job.work_mode is None else job.work_mode.lower() == v
    if category == "location":
        if job.city is None and job.country is None:
            return None
        return (job.city or "").lower() == v or (job.country or "").lower() == v
    if category == "role_family":
        return v in [f.lower() for f in job.families] if job.families else None
    if category == "skill":
        return v in [s.lower() for s in job.skills] if job.skills else None
    return None


def _when_holds(job: JobAttrs, when: dict[str, str]) -> bool | None:
    """All conditions true -> True; any false -> False; otherwise (unknown) None."""
    unknown = False
    for k, v in when.items():
        m = _match(job, k, v)
        if m is False:
            return False
        unknown |= m is None
    return None if unknown else True


@dataclass
class Verdict:
    decision: Literal["INCLUDE", "EXCLUDE", "VERIFY"] = "INCLUDE"
    reasons: list[str] = field(default_factory=list)
    excused_by: list[str] = field(default_factory=list)
    matched_prefer: list[str] = field(default_factory=list)
    matched_avoid: list[str] = field(default_factory=list)


def evaluate(prefs: list[Pref], job: JobAttrs, now: datetime) -> Verdict:
    live = [p for p in prefs if p.live(now)]
    v = Verdict()
    excs = [p for p in live if p.kind == "exception"]
    for p in live:
        if p.kind not in HARD or (p.when and _when_holds(job, p.when) is not True):
            continue
        m = _match(job, p.category, p.value)
        violated = (m is False) if p.kind == "require" else (m is True)
        unknown = m is None and p.kind == "require"
        if not violated and not unknown:
            continue
        label = f"{p.kind} {p.category}={p.value}"
        holds = [e for e in excs if e.category == p.category and e.value.lower() == p.value.lower()
                 and _when_holds(job, e.when) is True]
        if holds:
            v.excused_by.append(f"{label} excused by exception when {holds[0].when}")
            continue
        maybe = [e for e in excs if e.category == p.category and e.value.lower() == p.value.lower()
                 and _when_holds(job, e.when) is None]
        if violated and not maybe:
            v.decision = "EXCLUDE"
            v.reasons.append(f"violates {label}")
        elif v.decision != "EXCLUDE":
            v.decision = "VERIFY"
            v.reasons.append(f"cannot tell whether {label} is satisfied (job does not state it)")
    for p in live:
        if p.kind in ("prefer", "avoid") and (not p.when or _when_holds(job, p.when) is True):
            if _match(job, p.category, p.value):
                (v.matched_prefer if p.kind == "prefer" else v.matched_avoid).append(f"{p.category}={p.value}")
    return v


# ---- reducer ------------------------------------------------------------------------------------
def _snap(p: Pref) -> dict:
    return p.model_dump(mode="json")


def _active(prefs: list[Pref], now: datetime, **kw: str) -> list[Pref]:
    out = []
    for p in prefs:
        if p.live(now) and all(getattr(p, k) == v for k, v in kw.items()):
            out.append(p)
    return out


def _deactivate(prefs: list[Pref], p: Pref, changes: list[Change], reason: str, op: str = "deactivate") -> None:
    before = _snap(p)
    p.active, p.version = False, p.version + 1
    changes.append(Change(op, before, _snap(p), reason))


def _cascade(prefs: list[Pref], gone: Pref, now: datetime, changes: list[Change]) -> None:
    """Exceptions exist only to relax a specific require/exclude; retire them with it."""
    if gone.kind not in HARD:
        return
    for e in _active(prefs, now, kind="exception", category=gone.category):
        if e.value.lower() == gone.value.lower():
            _deactivate(prefs, e, changes, f"its {gone.kind} {gone.category}={gone.value} was retired",
                        "cascade_deactivate")


def _add(prefs: list[Pref], p: Pref, changes: list[Change], reason: str) -> None:
    prefs.append(p)
    changes.append(Change("add", None, _snap(p), reason))


def apply(prefs_in: list[Pref], intent: Intent, statement: str, now: datetime) -> ApplyResult:
    prefs = [p.model_copy(deep=True) for p in prefs_in]
    changes: list[Change] = []
    base = dict(source_statement=statement)

    if isinstance(intent, SetPref):
        same = [p for p in _active(prefs, now, kind=intent.kind, category=intent.category)
                if p.value.lower() == intent.value.lower() and not p.when]
        if same:
            return ApplyResult(prefs_in, noop=f"already set: {intent.kind} {intent.category}={intent.value}")
        if intent.kind == "prefer" and [p for p in _active(prefs, now, kind="require", category=intent.category)
                                          if p.value.lower() == intent.value.lower()]:
            return ApplyResult(prefs_in, noop=f"already required: {intent.category}={intent.value}")
        clash: list[Pref] = []
        if intent.kind == "require":
            clash = [p for p in _active(prefs, now, kind="require", category=intent.category)
                     if p.value.lower() != intent.value.lower()]
            clash += [p for p in _active(prefs, now, kind="avoid", category=intent.category)
                      if p.value.lower() == intent.value.lower()]
        elif intent.kind == "exclude":
            clash = [p for p in _active(prefs, now, kind="prefer", category=intent.category)
                     if p.value.lower() == intent.value.lower()]
            clash += [p for p in _active(prefs, now, kind="require", category=intent.category)
                      if p.value.lower() == intent.value.lower()]
        elif intent.kind == "prefer":
            clash = [p for p in _active(prefs, now, kind="exclude", category=intent.category)
                     if p.value.lower() == intent.value.lower()]
            clash += [p for p in _active(prefs, now, kind="avoid", category=intent.category)
                      if p.value.lower() == intent.value.lower()]
        elif intent.kind == "avoid":
            clash = [p for p in _active(prefs, now, kind="prefer", category=intent.category)
                     if p.value.lower() == intent.value.lower()]
        if clash and not intent.replace_cue:
            return ApplyResult(prefs_in, conflict=Conflict(
                f"'{statement}' conflicts with an existing preference. Say 'actually' / 'instead' / "
                "'no longer' to replace it, or forget the old one first.", [_snap(p) for p in clash]))
        for old in clash:
            _deactivate(prefs, old, changes, f"replaced by {intent.kind} {intent.category}={intent.value}",
                        "deactivate")
            _cascade(prefs, old, now, changes)
        _add(prefs, Pref(kind=intent.kind, category=intent.category, value=intent.value,
                         expires_at=intent.expires_at, **base), changes, "new preference")
        return ApplyResult(prefs, changes)

    if isinstance(intent, AllowLocation):
        when = {"location": intent.city} | ({"role_family": intent.family} if intent.family else {})
        reqs = _active(prefs, now, kind="require", category="work_mode")
        if reqs:
            made = False
            for r in reqs:
                if any(e.when == when and e.value.lower() == r.value.lower()
                       for e in _active(prefs, now, kind="exception", category="work_mode")):
                    continue
                _add(prefs, Pref(kind="exception", category="work_mode", value=r.value, when=when, **base),
                     changes, f"relaxes require work_mode={r.value}")
                made = True
            if not made:
                return ApplyResult(prefs_in, noop="that exception already exists")
            return ApplyResult(prefs, changes)
        pw = {"role_family": intent.family} if intent.family else {}
        if any(p.when == pw and p.value.lower() == intent.city.lower()
               for p in _active(prefs, now, kind="prefer", category="location")):
            return ApplyResult(prefs_in, noop="already set: prefer location")
        _add(prefs, Pref(kind="prefer", category="location", value=intent.city, when=pw, **base),
             changes, "no remote-only rule to relax; stored as a (conditional) location preference")
        return ApplyResult(prefs, changes)

    if isinstance(intent, AddException):
        excl = _active(prefs, now, kind="exclude", category=intent.relaxes_category)
        targets = [p for p in excl if intent.relaxes_value is None or p.value.lower() == intent.relaxes_value.lower()]
        hint = intent.when.get("skill")
        if hint and len(targets) > 1:
            fam = SKILL_FAMILY.get(hint.lower())
            narrowed = [p for p in targets if p.value.lower() == fam]
            targets = narrowed or targets
        if not targets:
            return ApplyResult(prefs_in, noop="there is no active exclusion to make an exception to")
        if len(targets) > 1:
            return ApplyResult(prefs_in, conflict=Conflict(
                "More than one exclusion could be relaxed; say which one.", [_snap(p) for p in targets]))
        t = targets[0]
        if any(e.when == intent.when and e.value.lower() == t.value.lower()
               for e in _active(prefs, now, kind="exception", category=t.category)):
            return ApplyResult(prefs_in, noop="that exception already exists")
        _add(prefs, Pref(kind="exception", category=t.category, value=t.value, when=intent.when, **base),
             changes, f"relaxes exclude {t.category}={t.value}")
        return ApplyResult(prefs, changes)

    if isinstance(intent, Remove):
        hits = [p for p in prefs if p.live(now)
                and (intent.category is None or p.category == intent.category)
                and (intent.value is None or p.value.lower() == intent.value.lower()
                     or intent.value.lower() in [w.lower() for w in p.when.values()])
                and (intent.kind is None or p.kind == intent.kind)
                and all(p.when.get(k, "").lower() == v.lower() for k, v in intent.when_has.items())]
        if not hits:
            return ApplyResult(prefs_in, noop="nothing matched what you asked me to forget")
        if len(hits) > 3:
            return ApplyResult(prefs_in, conflict=Conflict(
                "That would remove more than 3 preferences; please be more specific.", [_snap(p) for p in hits]))
        for p in hits:
            _deactivate(prefs, p, changes, "forgotten on request")
            _cascade(prefs, p, now, changes)
        return ApplyResult(prefs, changes)
    raise TypeError(f"unknown intent {intent!r}")


SKILL_FAMILY = {"react": "frontend", "typescript": "frontend", "javascript": "frontend", "next.js": "frontend",
                "kotlin": "mobile", "swift": "mobile", "flutter": "mobile", "pandas": "data",
                "pytorch": "ai", "django": "backend", "fastapi": "backend"}


# ---- (de)serialisation of intents: used when an LLM proposes one and a human must confirm it ----------
def intent_to_dict(i: Intent) -> dict:
    from dataclasses import asdict
    d = asdict(i)
    d["type"] = type(i).__name__
    if isinstance(d.get("expires_at"), datetime):
        d["expires_at"] = d["expires_at"].isoformat()
    return d


def intent_from_dict(d: dict) -> Intent:
    d = dict(d)
    t = d.pop("type")
    if t == "SetPref":
        if d.get("expires_at"):
            d["expires_at"] = datetime.fromisoformat(d["expires_at"])
        return SetPref(**d)
    return {"AllowLocation": AllowLocation, "AddException": AddException, "Remove": Remove}[t](**d)
