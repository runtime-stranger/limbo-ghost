"""Pydantic schemas for the LIMBO-GHOST HTTP and WebSocket API.

All inbound payloads are validated here before reaching any processing
code — this is the first line of defense against malformed or oversized
input. Field constraints mirror the physical ranges of the EEG metrics so
that nonsensical values are rejected at the boundary.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

PHASES: tuple[str, ...] = (
    "NORMAL",
    "HYPOXIA",
    "TERMINAL_DISCHARGE",
    "ISOELECTRIC_FLATLINE",
)


class HealthResponse(BaseModel):
    """Health-check payload."""

    status: str = "ok"
    model_loaded: bool
    channels: int
    fs: float


class ReconstructRequest(BaseModel):
    """HTTP batch reconstruction request."""

    waveform: list[list[float]] = Field(
        ..., description="(1, window_len) or (batch, 1, window_len) waveform."
    )
    fs: float = Field(250.0, gt=0.0, le=2000.0)

    @field_validator("waveform")
    @classmethod
    def _check_dimensions(cls, v: list[list[float]]) -> list[list[float]]:
        """Enforce a non-empty, consistently-sized waveform.

        Args:
            v: Raw waveform list.

        Returns:
            The validated waveform.

        Raises:
            ValueError: If the shape is inconsistent or the first axis
                has more than 8 elements.
        """
        if not v:
            raise ValueError("waveform must be non-empty.")
        n0: int = len(v[0])
        for row in v:
            if len(row) != n0:
                raise ValueError("All waveform rows must have equal length.")
        if len(v) > 8:
            raise ValueError("Batch dimension exceeds 8.")
        return v


class ReconstructResponse(BaseModel):
    """HTTP batch reconstruction response."""

    reconstructed: list[list[float]]
    latency_ms: float


class FeatureResponse(BaseModel):
    """Per-window metric snapshot."""

    spectral_entropy: float = Field(ge=0.0, le=1.0)
    lempel_ziv_complexity: float = Field(ge=0.0, le=1.0)
    phase_locking_value: float = Field(ge=0.0, le=1.0)
    alpha_gamma_ratio: float = Field(ge=0.0)
    collapse_index: float = Field(ge=0.0, le=1.0)
    phase: str = Field(...)
    band_powers: dict[str, float] = Field(default_factory=dict)


class UploadFilePlan(BaseModel):
    """One file of an announced upload."""

    name: str = Field(min_length=1, max_length=1000)
    size: int = Field(ge=0)


class UploadPlan(BaseModel):
    """Files that will arrive in pieces and form one recording."""

    files: list[UploadFilePlan] = Field(min_length=1, max_length=2000)


class AnalyzeResponse(BaseModel):
    """Response for uploaded EEG file analysis."""

    ok: bool = True
    filename: str
    title: str = ""
    source: str = "signal"
    document: dict[str, Any] | None = None
    category: dict[str, Any] = Field(default_factory=dict)
    scenario: dict[str, Any] = Field(default_factory=dict)
    verdict: dict[str, str] = Field(default_factory=dict)
    expert: dict[str, Any] = Field(default_factory=dict)
    window: dict[str, float] = Field(default_factory=dict)
    fs: float
    n_channels: int
    n_samples: int
    duration_s: float
    channel_names: list[str] = Field(default_factory=list)
    preview_channel: list[float] = Field(default_factory=list)
    preview_others: list[list[float]] = Field(default_factory=list)
    reconstructed_preview: list[float] | None = None
    metrics: FeatureResponse
    prediction: dict[str, Any]
    analysis_items: list[dict[str, Any]] = Field(default_factory=list)
    afterlife_predictions: list[dict[str, Any]] = Field(default_factory=list)
    quantum_predictions: list[dict[str, Any]] = Field(default_factory=list)
    context: dict[str, Any] | None = None
    story: dict[str, Any] = Field(default_factory=dict)
    notice: str


class StreamConfig(BaseModel):
    """Client-configurable streaming parameters."""

    window_s: float = Field(2.0, gt=0.5, le=10.0)
    chunk_s: float = Field(0.5, ge=0.1, le=2.0)
    stream_duration_s: float = Field(60.0, gt=1.0, le=600.0)
    seed: int = Field(42, ge=0)


class StreamMeta(BaseModel):
    """Optional metadata attached to a stream request."""

    subject_metadata: dict[str, Any] | None = None
    purpose: str = "research"
