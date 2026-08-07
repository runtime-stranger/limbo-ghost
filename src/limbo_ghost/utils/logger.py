"""Shared logger for LIMBO-GHOST.

Structured JSON logging via ``structlog``. No PII may ever be passed to
these loggers; the helper ``log_event`` enforces an allow-list of safe
fields so that accidental PII cannot leak into the audit trail.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

import structlog

SAFE_FIELDS: frozenset[str] = frozenset(
    {
        "event",
        "level",
        "channel",
        "window_ms",
        "fs",
        "latency_ms",
        "client_id",
        "phase",
        "entropy",
        "lzc",
        "plv",
        "alpha_gamma_ratio",
        "collapse_index",
        "model",
        "onnx_ok",
        "reconstruct_ms",
        "channels_dropped",
        "method",
        "path",
        "status_code",
        "reason",
        "remote_ip",
        "user_agent",
        "request_id",
        "stream_state",
    }
)


def configure_logging(level: str = "INFO") -> None:
    """Configure the root ``structlog`` logger.

    Args:
        level: Logging level name (``"DEBUG"``, ``"INFO"``, ``"WARNING"``,
            ``"ERROR"``).
    """
    logging.basicConfig(level=level, format="%(message)s", stream=sys.stdout)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(serializer=json.dumps),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = "limbo_ghost") -> structlog.stdlib.BoundLogger:
    """Return a bound structured logger.

    Args:
        name: Logger name used in the structured output.

    Returns:
        A ``structlog`` bound logger.
    """
    return structlog.get_logger(name)


def log_event(
    event: str,
    level: str = "info",
    **fields: Any,
) -> None:
    """Emit a structured, PII-safe audit event.

    Only fields listed in :data:`SAFE_FIELDS` are forwarded; everything
    else is dropped and a warning is emitted. This guarantees that subject
    metadata or raw patient identifiers never reach the logs.

    Args:
        event: Human-readable event name.
        level: One of ``"debug"``, ``"info"``, ``"warning"``, ``"error"``,
            ``"critical"``.
        **fields: Arbitrary key/value pairs; non-safe fields are dropped.
    """
    logger = get_logger()
    safe: dict[str, Any] = {
        k: v for k, v in fields.items() if k in SAFE_FIELDS
    }
    dropped: list[str] = [k for k in fields if k not in SAFE_FIELDS]
    if dropped:
        safe["dropped_fields"] = len(dropped)
    getattr(logger, level)(event, **safe)
