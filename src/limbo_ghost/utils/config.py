"""Application configuration loaded from environment variables.

Uses a plain dataclass + ``os.environ`` reader (no external dependency)
so the backend boots with zero configuration in demo mode while still
supporting ``.env``-style overrides. No secrets are ever logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(key: str, default: bool) -> bool:
    """Parse a boolean environment variable.

    Args:
        key: Environment variable name.
        default: Value returned when the variable is unset or unparsable.

    Returns:
        Parsed boolean.
    """
    raw: str | None = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int) -> int:
    """Parse an integer environment variable.

    Args:
        key: Environment variable name.
        default: Value returned when unset or unparsable.

    Returns:
        Parsed integer.
    """
    raw: str | None = os.environ.get(key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Type-safe application settings."""

    app_name: str = "LIMBO-GHOST"
    version: str = "0.1.0"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = 8000

    # Security.
    api_key: str | None = None
    allowed_origins: tuple[str, ...] = ("http://localhost:3000", "http://localhost:5173")
    rate_limit_per_minute: int = 120
    max_payload_kb: int = 512

    # Signal pipeline defaults.
    sample_rate: float = 250.0
    window_s: float = 2.0
    n_channels: int = 8
    model_path: str = "artifacts/dae.onnx"

    # Streaming.
    stream_duration_s: float = 60.0
    chunk_s: float = 0.5
    seed: int = 42

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from the process environment.

        Returns:
            A fully-populated :class:`Settings` instance.
        """
        return cls(
            debug=_env_bool("LIMBO_DEBUG", False),
            host=os.environ.get("LIMBO_HOST", "0.0.0.0"),
            port=_env_int("LIMBO_PORT", 8000),
            api_key=os.environ.get("LIMBO_API_KEY"),
            allowed_origins=tuple(
                o.strip()
                for o in os.environ.get(
                    "LIMBO_ALLOWED_ORIGINS",
                    "http://localhost:3000,http://localhost:5173",
                ).split(",")
                if o.strip()
            ),
            rate_limit_per_minute=_env_int("LIMBO_RATE_LIMIT", 120),
            max_payload_kb=_env_int("LIMBO_MAX_PAYLOAD_KB", 512),
            sample_rate=float(os.environ.get("LIMBO_FS", "250.0")),
            window_s=float(os.environ.get("LIMBO_WINDOW_S", "2.0")),
            n_channels=_env_int("LIMBO_CHANNELS", 8),
            model_path=os.environ.get("LIMBO_MODEL_PATH", "artifacts/dae.onnx"),
            stream_duration_s=float(os.environ.get("LIMBO_STREAM_DURATION_S", "60.0")),
            chunk_s=float(os.environ.get("LIMBO_CHUNK_S", "0.5")),
            seed=_env_int("LIMBO_SEED", 42),
        )

    @property
    def cors_origin_list(self) -> list[str]:
        """CORS origins as a list (FastAPI consumes a list).

        Returns:
            ``allowed_origins`` as a mutable list.
        """
        return list(self.allowed_origins)

    @property
    def model_file_exists(self) -> bool:
        """Whether the configured ONNX artifact exists on disk.

        Returns:
            ``True`` if ``model_path`` resolves to an existing file.
        """
        if not self.model_path:
            return False
        return Path(self.model_path).exists()
