from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import client_ip, current_session, extract_token, rate_limit, settings_dep
from app.api.errors import ApiError
from app.api.schemas import AuthOut, Credentials, LoginIn, UserOut
from app.core.config import Settings
from app.core.db import get_db
from app.core.ratelimit import limiter
from app.core.security import hash_password, needs_rehash, new_token, verify_password
from app.models.tables import AuditEvent, User, UserSession

router = APIRouter(prefix="/auth", tags=["auth"])
CSRF_NOTE = "state-changing cookie-authenticated requests need header X-Requested-With: matchlens"


def _user_out(u: User) -> UserOut:
    return UserOut(id=u.id, email=u.email, is_admin=u.is_admin, is_demo=u.is_demo)


def _start_session(db: Session, user: User, resp: Response, s: Settings) -> AuthOut:
    raw, h = new_token()
    exp = datetime.now(UTC) + timedelta(hours=s.session_ttl_hours)
    db.add(UserSession(user_id=user.id, token_hash=h, expires_at=exp))
    resp.set_cookie(s.session_cookie_name, raw, max_age=s.session_ttl_hours * 3600, httponly=True,
                    samesite="lax", secure=s.cookie_secure, path="/")
    return AuthOut(user=_user_out(user), token=raw, expires_at=exp)


@router.post("/register", response_model=AuthOut, status_code=201, description=CSRF_NOTE,
             dependencies=[Depends(rate_limit("register", 5, 3600))])
def register(body: Credentials, resp: Response, db: Session = Depends(get_db), s: Settings = Depends(settings_dep)
             ) -> AuthOut:
    if body.password.lower() == body.email.split("@")[0].lower():
        raise ApiError(422, "weak_password", "Password must not equal the email name.")
    user = User(email=body.email, password_hash=hash_password(body.password))
    db.add(user)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        # Trade-off (documented): revealing that an email is taken is needed for a usable sign-up flow.
        raise ApiError(409, "email_taken", "An account with this email already exists.") from None
    db.add(AuditEvent(user_id=user.id, action="auth.register"))
    out = _start_session(db, user, resp, s)
    db.commit()
    return out


@router.post("/login", response_model=AuthOut, dependencies=[Depends(rate_limit("login", 10, 60))])
def login(body: LoginIn, request: Request, resp: Response, db: Session = Depends(get_db),
          s: Settings = Depends(settings_dep)) -> AuthOut:
    wait = limiter.check(f"login-email:{body.email}", 5, 60)           # slows guessing against one account
    if wait is not None:
        raise ApiError(429, "rate_limited", "Too many sign-in attempts. Try again shortly.",
                       {"Retry-After": str(int(wait) + 1)})
    user = db.scalars(select(User).where(User.email == body.email)).first()
    if not verify_password(user.password_hash if user else None, body.password) or user is None:
        db.add(AuditEvent(user_id=user.id if user else None, action="auth.login_failed",
                          detail={"ip": client_ip(request)}))
        db.commit()
        raise ApiError(401, "invalid_credentials", "Incorrect email or password.")   # same message either way
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(body.password)
    db.add(AuditEvent(user_id=user.id, action="auth.login"))
    out = _start_session(db, user, resp, s)
    db.commit()
    return out


@router.post("/logout", status_code=204, description=CSRF_NOTE)
def logout(request: Request, resp: Response, cs: tuple[User, UserSession] = Depends(current_session),
           db: Session = Depends(get_db), s: Settings = Depends(settings_dep)) -> Response:
    _, sess = cs
    sess = db.get(UserSession, sess.id)
    if sess is not None:
        sess.revoked_at = datetime.now(UTC)
    db.add(AuditEvent(user_id=cs[0].id, action="auth.logout"))
    db.commit()
    resp = Response(status_code=204)
    resp.delete_cookie(s.session_cookie_name, path="/")
    return resp


@router.get("/me", response_model=UserOut)
def me(cs: tuple[User, UserSession] = Depends(current_session)) -> UserOut:
    return _user_out(cs[0])


__all__ = ["router", "extract_token"]
