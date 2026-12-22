from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import Services, current_user, services, settings_dep
from app.api.errors import ApiError
from app.api.schemas import ConfirmIn, StatementIn
from app.core.config import Settings
from app.core.db import get_db
from app.memory import model as M
from app.memory.store import ConfirmationRequired, MemoryStore, StaleHead, StatementResult
from app.models.tables import User

router = APIRouter(prefix="/profiles/preferences", tags=["preferences"])


def _pref(p: M.Pref) -> dict[str, Any]:
    return {"id": p.id, "kind": p.kind, "category": p.category, "value": p.value, "when": p.when,
            "active": p.active, "expires_at": p.expires_at, "source_statement": p.source_statement,
            "version": p.version}


def _result(r: StatementResult, head: int) -> dict[str, Any]:
    return {"change_set_id": r.change_set_id, "applied": r.applied, "head": head,
            "conflicts": [{"message": c.message, "existing": c.existing} for c in r.conflicts],
            "noops": r.noops, "unparsed": r.unparsed,
            "pending_confirmation": [{"clause": c, "intent": i} for c, i in r.pending_confirmation],
            "llm_used_for": r.llm_used_for, "rejected_llm_proposals": len(r.rejected_llm)}


@router.get("")
def list_preferences(include_inactive: bool = False, user: User = Depends(current_user),
                     db: Session = Depends(get_db)) -> dict[str, Any]:
    st = MemoryStore(db)
    prefs = st.load(user.id) if include_inactive else st.active(user.id, datetime.now(UTC))
    return {"items": [_pref(p) for p in prefs], "head": st.head(user.id)}


@router.patch("")
def apply_statement(body: StatementIn, user: User = Depends(current_user), db: Session = Depends(get_db),
                    s: Settings = Depends(settings_dep), svc: Services = Depends(services)) -> dict[str, Any]:
    """Apply a natural-language statement. Deterministic rules first; an optional LLM may propose more, but
    hard/destructive proposals are returned as `pending_confirmation` and change nothing."""
    st = MemoryStore(db)
    try:
        r = st.apply_statement(user.id, body.statement, expected_head=body.expected_head, provider=svc.llm(s))
    except StaleHead as e:
        db.rollback()
        raise ApiError(409, "stale_head", str(e)) from None
    db.commit()
    return _result(r, st.head(user.id))


@router.post("/confirm")
def confirm(body: ConfirmIn, user: User = Depends(current_user), db: Session = Depends(get_db)
            ) -> dict[str, Any]:
    st = MemoryStore(db)
    try:
        r = st.confirm_pending(user.id, body.clause, body.intent)
    except (KeyError, TypeError, ValueError):
        db.rollback()
        raise ApiError(422, "invalid_intent", "That proposal is not a valid preference change.") from None
    db.commit()
    return _result(r, st.head(user.id))


@router.get("/history")
def history(limit: int = Query(100, ge=1, le=500), user: User = Depends(current_user),
            db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = MemoryStore(db).history(user.id)[-limit:]
    return {"items": [{"id": v.id, "preference_id": v.preference_id, "change_set_id": v.change_set_id,
                       "op": v.op, "reason": v.change_reason, "before": v.before, "after": v.snapshot,
                       "undone": v.undone_at is not None, "created_at": v.created_at} for v in rows]}


@router.post("/undo")
def undo(user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    st = MemoryStore(db)
    cs = st.undo_last(user.id)
    if cs is None:
        raise ApiError(409, "nothing_to_undo", "There is no change left to undo.")
    db.commit()
    return {"undo_change_set_id": cs, "head": st.head(user.id)}


@router.delete("")
def purge(confirm: bool = False, user: User = Depends(current_user), db: Session = Depends(get_db)
          ) -> dict[str, Any]:
    """PERMANENTLY deletes all preferences and their history (not undoable)."""
    try:
        n = MemoryStore(db).purge(user.id, confirm=confirm)
    except ConfirmationRequired:
        raise ApiError(400, "confirmation_required",
                       "This permanently deletes your stored preferences. Repeat with ?confirm=true.") from None
    db.commit()
    return {"deleted": n}
