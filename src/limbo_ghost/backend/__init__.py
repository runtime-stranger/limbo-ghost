"""Secure FastAPI backend for LIMBO-GHOST.

Submodules:
    schemas:   Pydantic request/response models (input validation).
    security:  API-key auth, rate limiting, CORS wiring.
    streaming: Real-time analysis engine + WebSocket handler.
    app:       FastAPI application factory.
"""

from limbo_ghost.backend.app import create_app

__all__ = ["create_app"]
