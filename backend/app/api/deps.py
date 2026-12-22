from collections.abc import Callable
from datetime import UTC, datetime

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.errors import ApiError
from app.core.config import Settings, get_settings
from app.core.db import get_db
from app.core.ratelimit import limiter
from app.core.security import token_hash
from app.embeddings.service import CachedEmbedder, EmbeddingError, SentenceTransformerEmbedder
from app.llm.base import ResilientProvider
from app.llm.errors import LLMError
from app.llm.factory import build_provider
from app.models.tables import User, UserSession

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
CSRF_HEADER, CSRF_VALUE = "x-requested-with", "matchlens"


def settings_dep() -> Settings:
    return get_settings()


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"   # proxy headers are NOT trusted


def rate_limit(name: str, limit: int, window_s: float, per: str = "ip") -> Callable[..., None]:
    def dep(request: Request) -> None:
        who = (str(getattr(request.state, "user_id", "") or "") if per == "user" else "") or client_ip(request)
        wait = limiter.check(f"{name}:{who}", limit, window_s)
        if wait is not None:
            raise ApiError(429, "rate_limited", "Too many requests. Please slow down.",
                           {"Retry-After": str(int(wait) + 1)})
    return dep


def extract_token(request: Request, s: Settings) -> tuple[str | None, str]:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None, "bearer"
    return request.cookies.get(s.session_cookie_name), "cookie"


def current_session(request: Request, db: Session = Depends(get_db), s: Settings = Depends(settings_dep)
                    ) -> tuple[User, UserSession]:
    raw, via = extract_token(request, s)
    if not raw:
        raise ApiError(401, "not_authenticated", "Please sign in.")
    if via == "cookie" and request.method not in SAFE_METHODS and \
            request.headers.get(CSRF_HEADER, "").lower() != CSRF_VALUE:
        raise ApiError(403, "csrf", "Missing X-Requested-With header.")
    now = datetime.now(UTC)
    sess = db.scalars(select(UserSession).where(UserSession.token_hash == token_hash(raw))).first()
    if sess is None or sess.revoked_at is not None or sess.expires_at <= now:
        raise ApiError(401, "not_authenticated", "Your session has expired. Please sign in again.")
    user = db.get(User, sess.user_id)
    if user is None:
        raise ApiError(401, "not_authenticated", "Please sign in.")
    request.state.user_id = user.id
    return user, sess


def current_user(cs: tuple[User, UserSession] = Depends(current_session)) -> User:
    return cs[0]


def admin_user(user: User = Depends(current_user)) -> User:
    if not user.is_admin:
        raise ApiError(403, "forbidden", "Administrator access required.")
    return user


# ---- process-wide services (embedder, LLM): overridable in tests, lazy, failure-tolerant -------------
class Services:
    def __init__(self) -> None:
        self._emb: CachedEmbedder | None = None
        self._emb_failed_at: float | None = None
        self._llm: ResilientProvider | None = None
        self._llm_built = False
        self.llm_error: str | None = None

    def embedder(self, s: Settings) -> CachedEmbedder | None:
        """None => semantic retrieval unavailable; callers degrade to keyword-only."""
        import time
        if not s.embeddings_enabled:
            return None
        if self._emb is not None:
            return self._emb
        if self._emb_failed_at and time.monotonic() - self._emb_failed_at < 60:
            return None
        try:
            emb = CachedEmbedder(SentenceTransformerEmbedder())
            emb.embed_one("warm-up")
            self._emb = emb
        except EmbeddingError:
            self._emb_failed_at = time.monotonic()
        return self._emb

    def llm(self, s: Settings) -> ResilientProvider | None:
        if not self._llm_built:
            try:
                self._llm = build_provider(s)
            except LLMError as e:
                self.llm_error = type(e).__name__
            self._llm_built = True
        return self._llm


_services = Services()


def services() -> Services:
    return _services
