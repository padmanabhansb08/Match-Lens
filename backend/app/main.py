import logging
import re
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api import errors
from app.api.deps import Services, services, settings_dep
from app.api.routes import account, auth, evaluations, feedback, jobs, preferences, profiles, recommendations
from app.core.config import Settings, get_settings
from app.core.db import get_db

settings = get_settings()
log = logging.getLogger("matchlens.access")
RID_OK = re.compile(r"^[A-Za-z0-9_.-]{8,64}$")

app = FastAPI(title=settings.app_name, version=settings.version, docs_url="/api/docs", redoc_url=None,
              openapi_url="/api/openapi.json")
errors.install(app)
app.add_middleware(
    CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-Requested-With", "Authorization", "X-Request-ID"],
)


@app.middleware("http")
async def envelope(request: Request, call_next):  # type: ignore[no-untyped-def]
    """Request ID, body-size limit, security headers and a PII-free access log (no query string, no bodies)."""
    supplied = request.headers.get("x-request-id", "")
    rid = supplied if RID_OK.match(supplied) else uuid.uuid4().hex     # never trust header content in logs
    request.state.request_id = rid
    t0 = time.perf_counter()
    try:
        if int(request.headers.get("content-length", "0") or 0) > get_settings().max_body_bytes:
            resp: Response = JSONResponse({"error": {"code": "payload_too_large", "message": "Request body too large.",
                                                     "request_id": rid}}, status_code=413)
        else:
            resp = await call_next(request)
    except Exception as e:  # noqa: BLE001 - last-resort guard; details are never returned
        log.error("unhandled %s request_id=%s", type(e).__name__, rid)
        resp = JSONResponse({"error": {"code": "internal_error", "message": "Something went wrong on our side.",
                                       "request_id": rid}}, status_code=500)
    resp.headers["x-request-id"] = rid
    resp.headers["x-content-type-options"] = "nosniff"
    resp.headers["x-frame-options"] = "DENY"
    resp.headers["referrer-policy"] = "no-referrer"
    if request.url.path.startswith("/api/v1"):
        resp.headers["cache-control"] = "no-store"
    log.info("%s %s %s %.1fms rid=%s user=%s", request.method, request.url.path, resp.status_code,
             (time.perf_counter() - t0) * 1000, rid, getattr(request.state, "user_id", "-"))
    return resp


system = APIRouter(tags=["system"])


@system.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@system.get("/version")
def version(s: Settings = Depends(settings_dep)) -> dict[str, str]:
    return {"name": s.app_name, "version": s.version, "llm_provider": s.llm_provider}


@system.get("/ready")
def ready(db: Session = Depends(get_db), s: Settings = Depends(settings_dep), svc: Services = Depends(services)
          ) -> Any:
    """Dependency status. 503 only when the database (a hard dependency) is down; a missing embedding model or
    LLM is reported as `degraded` because the product keeps working without them."""
    checks: dict[str, str] = {}
    try:
        db.execute(text("select 1"))
        checks["database"] = "ok"
        checks["migrations"] = "ok" if db.execute(text("select 1 from alembic_version")).first() else "missing"
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"status": "unavailable", "checks": {"database": f"error:{type(e).__name__}"}},
                            status_code=503)
    checks["embeddings"] = "disabled" if not s.embeddings_enabled else ("ok" if svc._emb else "not_loaded")
    checks["llm"] = "disabled" if s.llm_provider.lower() in ("", "disabled", "none") else (
        "configured" if not svc.llm_error else f"error:{svc.llm_error}")
    degraded = [k for k in ("embeddings",) if checks[k] in ("disabled", "not_loaded")]
    return {"status": "degraded" if degraded else "ok", "checks": checks, "degraded": degraded}


api = APIRouter(prefix="/api/v1")
api.include_router(system)
for r in (auth.router, profiles.router, preferences.router, jobs.router, recommendations.router,
          evaluations.router, feedback.router, account.router):
    api.include_router(r)
app.include_router(api)
