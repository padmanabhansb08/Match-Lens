"""In-memory convenience wrapper: parse a statement and apply it with the pure reducer.
Used by the scenario evaluation; the Postgres store follows the same sequence of calls."""
from dataclasses import dataclass, field
from datetime import datetime

from app.memory import model as M
from app.memory.extractor import parse


@dataclass
class Turn:
    applied: list[str] = field(default_factory=list)
    conflicts: list[M.Conflict] = field(default_factory=list)
    noops: list[str] = field(default_factory=list)
    unparsed: list[str] = field(default_factory=list)
    changes: list[M.Change] = field(default_factory=list)


def say(prefs: list[M.Pref], statement: str, now: datetime) -> tuple[list[M.Pref], Turn]:
    parsed = parse(statement, now)
    t = Turn(unparsed=list(parsed.unparsed))
    cur = prefs
    for clause, intent in parsed.intents:
        out = M.apply(cur, intent, clause, now)
        if out.conflict:
            t.conflicts.append(out.conflict)
        elif out.noop:
            t.noops.append(out.noop)
        else:
            cur = out.prefs
            t.changes.extend(out.changes)
            t.applied.extend(c.reason for c in out.changes)
    return cur, t


def undo_turn(prefs: list[M.Pref], turn: Turn) -> list[M.Pref]:
    """Reverse one turn's changes on an in-memory list (mirror of MemoryStore.undo_last)."""
    out = [p.model_copy(deep=True) for p in prefs]
    by_id = {id(p): p for p in out}
    for ch in reversed(turn.changes):
        key = (ch.after or ch.before)
        if ch.before is None:                      # an add -> deactivate the added pref
            for p in out:
                if p.key() == M.Pref(**{**key}).key() and p.active:
                    p.active = False
                    break
        else:
            for p in out:
                if p.key() == M.Pref(**{**ch.before}).key():
                    p.active = bool(ch.before.get("active", True))
    del by_id
    return out
