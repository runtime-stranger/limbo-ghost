"""Backend security middleware: API-key auth, rate limiting, CORS.

The layer is intentionally minimal and dependency-light:
    * Header-based ``X-API-Key`` authentication.
    * In-memory sliding-window rate limiting (``slowapi``).
    * Explicit CORS allow-list, never ``*`` for credentialed endpoints.
"""

from __future__ import annotations

from collections.abc import Callable

from fastapi import FastAPI, Request, WebSocket, status
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.responses import JSONResponse

from limbo_ghost.utils.logger import log_event
from limbo_ghost.utils.security import validate_api_key

# In-memory limiter keyed by remote address.
limiter = Limiter(key_func=get_remote_address)


def _rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Return a JSON 429 when a client exceeds its rate limit.

    Args:
        request: Incoming request.
        exc: Raised rate-limit exception.

    Returns:
        JSON 429 response.
    """
    log_event("security.rate_limited", level="warning", reason=str(exc.detail))
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"detail": "Rate limit exceeded. Slow down."},
    )


def install_security_middleware(
    app: FastAPI,
    api_key: str | None,
    allowed_origins: list[str],
) -> None:
    """Attach CORS, rate limiting, and exception handlers to the app.

    Args:
        app: FastAPI application.
        api_key: Expected ``X-API-Key`` value; ``None`` disables auth.
        allowed_origins: CORS origin allow-list.
    """
    allow_all = len(allowed_origins) == 1 and allowed_origins[0] == "*"
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else allowed_origins,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


def authorize_request(
    request: Request,
    expected_key: str | None,
) -> None:
    """Validate the ``X-API-Key`` header for an HTTP request.

    Args:
        request: Incoming request.
        expected_key: Expected API key; ``None`` bypasses auth.

    Raises:
        HTTPException: If the key is missing or invalid and auth is
            enabled.
    """
    from fastapi import HTTPException

    if expected_key is None:
        return
    provided: str | None = request.headers.get("X-API-Key")
    if not validate_api_key(provided, expected_key):
        log_event("security.auth_failed", level="warning", path=request.url.path)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )


async def authorize_websocket(
    websocket: WebSocket,
    expected_key: str | None,
) -> bool:
    """Accept a WebSocket and check its credentials.

    Browsers cannot send the ``X-API-Key`` header, so the connection is
    always accepted first and authentication is deferred to the caller,
    which may validate the header *or* an ``auth`` field in the first
    JSON message.

    Args:
        websocket: Upgrading WebSocket connection.
        expected_key: Expected API key; ``None`` bypasses auth.

    Returns:
        ``True`` if auth is disabled or the header key is valid; ``False``
        if auth is enabled and the header key is missing/invalid (the
        caller must then check the first message).
    """
    await websocket.accept()
    if expected_key is None:
        return True
    provided: str | None = websocket.headers.get("X-API-Key")
    if validate_api_key(provided, expected_key):
        return True
    log_event("security.ws_header_auth_missing", level="warning")
    return False


def wrap_rate_limit() -> Callable:
    """Return the default per-minute rate limiter decorator.

    Returns:
        A ``slowapi`` limiter decorator configured from environment.
    """
    from limbo_ghost.utils.config import Settings

    per_minute: int = Settings.from_env().rate_limit_per_minute
    return limiter.limit(f"{per_minute}/minute")
