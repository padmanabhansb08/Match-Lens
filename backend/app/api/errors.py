"""One error envelope for every failure: {"error": {"code", "message", "request_id", "details"?}}.
Messages never contain SQL, stack traces, secrets or request bodies."""
import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

log = logging.getLogger("matchlens.api")


class ApiError(HTTPException):
    def __init__(self, status: int, code: str, message: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(status_code=status, detail={"code": code, "message": message}, headers=headers)


def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", "-")


def install(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)     # also catches routing 404/405
    async def http_exc(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        d = exc.detail if isinstance(exc.detail, dict) and "code" in exc.detail else {
            "code": {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error"),
            "message": str(exc.detail)}
        return JSONResponse({"error": {**d, "request_id": _rid(request)}}, status_code=exc.status_code,
                            headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
                   for e in exc.errors()][:20]            # never echo the submitted values
        return JSONResponse({"error": {"code": "validation_error", "message": "Request validation failed",
                                       "details": details, "request_id": _rid(request)}}, status_code=422)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled %s request_id=%s", type(exc).__name__, _rid(request))   # type only, no message/body
        return JSONResponse({"error": {"code": "internal_error", "message": "Something went wrong on our side.",
                                       "request_id": _rid(request)}}, status_code=500)
