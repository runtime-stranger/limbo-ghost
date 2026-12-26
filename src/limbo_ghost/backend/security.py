"""Backend security middleware: API-key auth, rate limiting, CORS.

The layer is intentionally minimal and dependency-light:
    * Header-based ``X-API-Key`` authentication.
    * In-memory sliding-window rate limiting (``slowapi``).
    * Explicit CORS allow-list, never ``*`` for credentialed endpoints.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, WebSocket, status
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address
from starlette.responses import JSONResponse

from limbo_ghost.utils.logger import log_event
from limbo_ghost.utils.security import validate_api_key

SAFE_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
    (b"content-security-policy", b"frame-ancestors 'none'; object-src 'none'; base-uri 'none'"),
)


class HardeningMiddleware:
    """Refuse oversized bodies before they are stored and add safe headers."""

    def __init__(self, app: Any, max_body: int) -> None:
        self.app = app
        self.max_body = max_body

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        """Handle one ASGI connection."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_safe(message: Any) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message.get("headers", []), *SAFE_HEADERS]
            await send(message)

        size = dict(scope["headers"]).get(b"content-length", b"0")
        if not size.isdigit() or int(size) > self.max_body:
            limit = self.max_body // 1024**2
            refusal = JSONResponse(
                {"detail": f"Dosya çok büyük (en fazla {limit} MB)."}, status_code=413
            )
            await refusal(scope, receive, send_safe)
            return
        await self.app(scope, receive, send_safe)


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
    per_minute: int = 120,
    max_body: int = 10 * 1024**3,
) -> None:
    """Attach CORS, rate limiting, and exception handlers to the app.

    Args:
        app: FastAPI application.
        api_key: Expected ``X-API-Key`` value; ``None`` disables auth.
        allowed_origins: CORS origin allow-list.
        per_minute: Requests allowed per client address, route and minute.
        max_body: Largest accepted request body in bytes.
    """
    app.state.limiter = Limiter(
        key_func=get_remote_address, default_limits=[f"{per_minute}/minute"]
    )
    app.add_middleware(SlowAPIMiddleware)
    allow_all = len(allowed_origins) == 1 and allowed_origins[0] == "*"
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else allowed_origins,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(HardeningMiddleware, max_body=max_body)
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
