from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user, rate_limit, settings_dep
from app.api.errors import ApiError
from app.api.routes.preferences import _pref
from app.api.routes.profiles import get_profile, profile_out
from app.api.schemas import DeleteAccountIn
from app.core.config import Settings
from app.core.db import get_db
from app.core.security import verify_password
from app.memory.store import MemoryStore
from app.models.tables import AuditEvent, RecommendationRun, User

router = APIRouter(prefix="/account", tags=["account"])


@router.get("/export", dependencies=[Depends(rate_limit("export", 5, 3600, per="user"))])
def export_data(user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    """Everything stored about the signed-in user (GDPR-style export). Password hash and session tokens
    are deliberately excluded."""
    p = get_profile(db, user)
    st = MemoryStore(db)
    runs = db.scalars(select(RecommendationRun).where(RecommendationRun.user_id == user.id)
                      .order_by(RecommendationRun.id)).all()
    return {"exported_at": datetime.now(UTC), "account": {"id": user.id, "email": user.email,
                                                          "created_at": user.created_at},
            "profile": profile_out(db, p) if p else None,
            "preferences": [_pref(x) for x in st.load(user.id)],
            "preference_history": [{"op": v.op, "reason": v.change_reason, "before": v.before, "after": v.snapshot,
                                    "created_at": v.created_at} for v in st.history(user.id)],
            "recommendation_runs": [{"id": r.id, "created_at": r.created_at, "funnel": r.funnel,
                                     "zero_match_category": r.zero_match_category, "config": r.config}
                                    for r in runs]}


@router.delete("", status_code=204)
def delete_account(body: DeleteAccountIn, user: User = Depends(current_user), db: Session = Depends(get_db),
                   s: Settings = Depends(settings_dep)) -> Response:
    """Irreversibly deletes the account and everything that cascades from it."""
    if not verify_password(user.password_hash, body.password):
        raise ApiError(403, "invalid_password", "Password is incorrect.")
    db.add(AuditEvent(user_id=None, action="account.deleted", detail={"user_id": user.id}))
    db.delete(db.get(User, user.id))
    db.commit()
    resp = Response(status_code=204)
    resp.delete_cookie(s.session_cookie_name, path="/")
    return resp
