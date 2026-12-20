"""PostgreSQL persistence for preference memory.

* every statement runs in ONE transaction holding a per-user advisory lock, so concurrent updates are
  serialised instead of overwriting each other;
* every change writes a preference_versions row (before/after) tagged with a change_set_id;
* undo reverses the latest not-yet-undone change set (and is itself recorded);
* nothing is physically deleted except by `purge(confirm=True)`.
All queries are scoped by user_id (data isolation).
"""
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.llm.base import ResilientProvider
from app.memory import model as M
from app.memory.llm_extractor import parse_statement
from app.models.tables import AuditEvent, Preference, PreferenceVersion


class ConfirmationRequired(Exception):
    pass


class StaleHead(Exception):
    """expected_head no longer matches: someone else changed the memory in between."""


@dataclass
class StatementResult:
    change_set_id: str | None
    applied: list[str] = field(default_factory=list)
    conflicts: list[M.Conflict] = field(default_factory=list)
    noops: list[str] = field(default_factory=list)
    unparsed: list[str] = field(default_factory=list)
    pending_confirmation: list[tuple[str, dict]] = field(default_factory=list)   # LLM-proposed hard changes
    rejected_llm: list[dict] = field(default_factory=list)
    llm_used_for: list[str] = field(default_factory=list)


def _row_to_pref(r: Preference) -> M.Pref:
    return M.Pref(id=r.id, kind=r.kind, category=r.category, value=r.value, when=dict(r.conditions or {}),
                  active=r.active, expires_at=r.expires_at, source_statement=r.source_statement,
                  confidence=r.confidence, version=r.version)


class MemoryStore:
    def __init__(self, session: Session) -> None:
        self.s = session

    # ---- reads -----------------------------------------------------------------------------
    def load(self, user_id: int) -> list[M.Pref]:
        rows = self.s.scalars(select(Preference).where(Preference.user_id == user_id).order_by(Preference.id))
        return [_row_to_pref(r) for r in rows]

    def active(self, user_id: int, now: datetime | None = None) -> list[M.Pref]:
        now = now or datetime.now(UTC)
        return [p for p in self.load(user_id) if p.live(now)]

    def head(self, user_id: int) -> int:
        return self.s.scalar(select(func.coalesce(func.max(PreferenceVersion.id), 0)).join(
            Preference, Preference.id == PreferenceVersion.preference_id).where(Preference.user_id == user_id)) or 0

    def history(self, user_id: int) -> list[PreferenceVersion]:
        return list(self.s.scalars(select(PreferenceVersion).join(
            Preference, Preference.id == PreferenceVersion.preference_id).where(
            Preference.user_id == user_id).order_by(PreferenceVersion.id)))

    # ---- writes ----------------------------------------------------------------------------
    def _lock(self, user_id: int) -> None:
        self.s.execute(text("select pg_advisory_xact_lock(7001, :u)"), {"u": user_id})

    def _persist(self, user_id: int, changes: list[M.Change], cs: str, statement: str) -> None:
        for ch in changes:
            if ch.before is None:
                a = ch.after or {}
                row = Preference(user_id=user_id, kind=a["kind"], category=a["category"], value=a["value"],
                                 conditions=a.get("when", {}), active=True,
                                 expires_at=_dt(a.get("expires_at")), source_statement=statement, source="chat",
                                 confidence=a.get("confidence", 1.0), version=1)
                self.s.add(row)
                self.s.flush()
                snap = {**a, "id": row.id}
                self.s.add(PreferenceVersion(preference_id=row.id, snapshot=snap, before=None, change_set_id=cs,
                                             op=ch.op, change_reason=ch.reason))
            else:
                row = self.s.get(Preference, ch.before["id"])
                assert row is not None and row.user_id == user_id
                row.active = bool((ch.after or {}).get("active", False))
                row.version = (ch.after or {}).get("version", row.version + 1)
                self.s.flush()
                self.s.add(PreferenceVersion(preference_id=row.id, snapshot=ch.after, before=ch.before,
                                             change_set_id=cs, op=ch.op, change_reason=ch.reason))

    def apply_statement(self, user_id: int, statement: str, now: datetime | None = None,
                        expected_head: int | None = None,
                        provider: ResilientProvider | None = None) -> StatementResult:
        now = now or datetime.now(UTC)
        self._lock(user_id)
        if expected_head is not None and self.head(user_id) != expected_head:
            raise StaleHead(f"memory changed (head {self.head(user_id)} != {expected_head})")
        parsed = parse_statement(statement, now, provider)   # provider=None -> deterministic rules only
        res = StatementResult(change_set_id=None, unparsed=list(parsed.unparsed),
                              pending_confirmation=list(parsed.pending), rejected_llm=list(parsed.rejected),
                              llm_used_for=list(parsed.llm_used_for))
        cs = str(uuid.uuid4())
        wrote = False
        for clause, intent in parsed.apply_now:
            out = M.apply(self.load(user_id), intent, clause, now)
            if out.conflict:
                res.conflicts.append(out.conflict)
            elif out.noop:
                res.noops.append(out.noop)
            else:
                self._persist(user_id, out.changes, cs, clause)
                wrote = True
                res.applied.extend(f"{c.op}: {c.reason}" for c in out.changes)
        res.change_set_id = cs if wrote else None
        return res

    def confirm_pending(self, user_id: int, clause: str, intent: dict, now: datetime | None = None) -> StatementResult:
        """Apply an LLM-proposed intent that the USER explicitly confirmed. The intent dict is re-validated
        by `intent_from_dict` and still goes through the reducer (conflicts etc. still apply)."""
        now = now or datetime.now(UTC)
        self._lock(user_id)
        res = StatementResult(change_set_id=None)
        out = M.apply(self.load(user_id), M.intent_from_dict(intent), clause, now)
        if out.conflict:
            res.conflicts.append(out.conflict)
        elif out.noop:
            res.noops.append(out.noop)
        else:
            cs = str(uuid.uuid4())
            self._persist(user_id, out.changes, cs, clause)
            res.change_set_id = cs
            res.applied.extend(f"{c.op}: {c.reason}" for c in out.changes)
        return res

    def undo_last(self, user_id: int) -> str | None:
        """Reverse the most recent change set that has not been undone. Returns the undo change-set id."""
        self._lock(user_id)
        last = self.s.execute(select(PreferenceVersion.change_set_id).join(
            Preference, Preference.id == PreferenceVersion.preference_id).where(
            Preference.user_id == user_id, PreferenceVersion.undone_at.is_(None),
            PreferenceVersion.op != "undo").order_by(PreferenceVersion.id.desc()).limit(1)).scalar()
        if last is None:
            return None
        rows = list(self.s.scalars(select(PreferenceVersion).where(
            PreferenceVersion.change_set_id == last).order_by(PreferenceVersion.id.desc())))
        cs, now = str(uuid.uuid4()), datetime.now(UTC)
        for v in rows:
            pref = self.s.get(Preference, v.preference_id)
            assert pref is not None and pref.user_id == user_id
            target = v.before if v.before is not None else {**v.snapshot, "active": False}
            cur = {**v.snapshot}
            pref.active = bool(target.get("active", False))
            pref.version += 1
            self.s.flush()
            self.s.add(PreferenceVersion(preference_id=pref.id, snapshot={**target, "version": pref.version},
                                         before=cur, change_set_id=cs, op="undo",
                                         change_reason=f"undo of change set {last}"))
            v.undone_at = now
        return cs

    def purge(self, user_id: int, confirm: bool = False) -> int:
        """PERMANENTLY delete all of a user's preferences and their history. Requires confirm=True."""
        if not confirm:
            raise ConfirmationRequired("purge permanently deletes all stored preferences; pass confirm=True")
        self._lock(user_id)
        n = self.s.query(Preference).filter(Preference.user_id == user_id).delete(synchronize_session=False)
        self.s.add(AuditEvent(user_id=user_id, action="preferences.purge", detail={"rows": n}))
        return n


def _dt(v: str | None) -> datetime | None:
    return datetime.fromisoformat(v) if v else None
