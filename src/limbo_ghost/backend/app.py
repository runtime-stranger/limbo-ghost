"""FastAPI application factory for the LIMBO-GHOST backend.

Exposes:
    * ``GET /api/health``          - liveness + model status.
    * ``POST /api/reconstruct``    - batch ONNX reconstruction.
    * ``POST /api/features``       - synchronous feature extraction.
    * ``WS /ws/eeg-stream``        - real-time streaming analysis.

Every HTTP endpoint enforces the ``X-API-Key`` header when the API key is
configured; the WebSocket endpoint validates the header at upgrade time.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from limbo_ghost.backend.schemas import (
    FeatureResponse,
    HealthResponse,
    ReconstructRequest,
    ReconstructResponse,
    StreamConfig,
    StreamMeta,
)
from limbo_ghost.backend.security import (
    authorize_request,
    authorize_websocket,
    install_security_middleware,
)
from limbo_ghost.backend.streaming import RealtimeEngine
from limbo_ghost.models.onnx_export import OnnxInferenceEngine
from limbo_ghost.processing import ProcessingConfig, ProcessingPipeline
from limbo_ghost.utils.config import Settings
from limbo_ghost.utils.logger import configure_logging, log_event

logger = logging.getLogger(__name__)

# Research-only notice; must be served to every client.
RESEARCH_NOTICE: str = (
    "FOR RESEARCH & EDUCATIONAL USE ONLY. NOT INTENDED FOR CLINICAL "
    "DIAGNOSIS OR PATIENT CARE (SaMD/FDA/CE MDR Exempt)."
)


def _api_key_dependency(cfg: Settings) -> Any:
    """Build a FastAPI dependency enforcing the API key.

    Args:
        cfg: Application settings holding the expected key.

    Returns:
        A callable dependency that authorizes each request.
    """

    def dependency(request: Request) -> None:
        authorize_request(request, cfg.api_key)

    return dependency


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build a fully-configured FastAPI application.

    Args:
        settings: Application settings; defaults to environment-based
            settings.

    Returns:
        A ready :class:`FastAPI` instance.
    """
    cfg: Settings = settings or Settings.from_env()
    configure_logging("DEBUG" if cfg.debug else "INFO")

    app: FastAPI = FastAPI(
        title=f"{cfg.app_name} — {RESEARCH_NOTICE}",
        version=cfg.version,
        description=(
            "Near-death neural decay & last-signal recovery analyzer. "
            + RESEARCH_NOTICE
        ),
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])
    install_security_middleware(app, cfg.api_key, cfg.cors_origin_list)

    engine: RealtimeEngine = RealtimeEngine(
        fs=cfg.sample_rate,
        n_channels=cfg.n_channels,
        window_s=cfg.window_s,
        seed=cfg.seed,
        model_path=cfg.model_path if cfg.model_file_exists else None,
    )

    reconstructor: OnnxInferenceEngine | None = None
    if cfg.model_file_exists:
        try:
            reconstructor = OnnxInferenceEngine(cfg.model_path)
        except RuntimeError as exc:
            log_event("app.reconstructor_unavailable", level="warning", reason=str(exc))

    auth: Any = Depends(_api_key_dependency(cfg))

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        """Report liveness and AI-runtime status.

        Returns:
            Health payload including model presence.
        """
        return HealthResponse(
            status="ok",
            model_loaded=cfg.model_file_exists,
            channels=cfg.n_channels,
            fs=cfg.sample_rate,
        )

    @app.post(
        "/api/reconstruct",
        response_model=ReconstructResponse,
        tags=["ai"],
        dependencies=[auth],
    )
    async def reconstruct(payload: ReconstructRequest) -> ReconstructResponse:
        """Denoise a corrupted waveform via the ONNX engine.

        Args:
            payload: Validated reconstruction request.

        Returns:
            Reconstructed waveform plus measured latency.

        Raises:
            HTTPException: 503 if no ONNX artifact is configured; 400 on
                shape errors.
        """
        if reconstructor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No ONNX reconstruction model is loaded.",
            )
        arr: np.ndarray = np.asarray(payload.waveform, dtype=np.float32)
        try:
            out, latency = reconstructor.reconstruct_with_latency(arr)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        width: int = arr.shape[-1]
        return ReconstructResponse(
            reconstructed=out.reshape(-1, width).tolist(),
            latency_ms=round(latency, 3),
        )

    @app.post(
        "/api/features",
        response_model=FeatureResponse,
        tags=["analysis"],
        dependencies=[auth],
    )
    async def features(payload: ReconstructRequest) -> FeatureResponse:
        """Compute consciousness metrics from a submitted waveform.

        Args:
            payload: Waveform payload.

        Returns:
            A populated feature frame.

        Raises:
            HTTPException: 400 if the waveform is not a valid segment.
        """
        data: np.ndarray = np.asarray(payload.waveform, dtype=np.float64)
        try:
            frame = ProcessingPipeline(ProcessingConfig(fs=payload.fs)).run(data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return FeatureResponse(
            spectral_entropy=frame.spectral_entropy,
            lempel_ziv_complexity=frame.lempel_ziv_complexity,
            phase_locking_value=frame.phase_locking_value,
            alpha_gamma_ratio=frame.alpha_gamma_ratio,
            collapse_index=frame.collapse_index,
            phase="UNKNOWN",
            band_powers=frame.band_powers,
        )

    @app.websocket("/ws/eeg-stream")
    async def eeg_stream(websocket: WebSocket) -> None:
        """Stream real-time analyzed EEG frames to a client.

        Args:
            websocket: Upgraded WebSocket connection.

        Raises:
            WebSocketDisconnect: On client-initiated disconnect.
        """
        header_ok: bool = await authorize_websocket(websocket, cfg.api_key)
        log_event("stream.connected", stream_state="open")

        config: StreamConfig = StreamConfig(
            window_s=cfg.window_s, chunk_s=cfg.chunk_s
        )
        try:
            init: dict[str, Any] = await websocket.receive_json()
            # Browser WebSockets cannot set the X-API-Key header, so when
            # the header check failed, accept the key from the first JSON
            # message instead.
            if cfg.api_key is not None and not header_ok:
                from limbo_ghost.utils.security import validate_api_key

                provided: Any = init.get("auth")
                if not validate_api_key(provided, cfg.api_key):
                    log_event("stream.auth_failed", level="warning")
                    await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
                    return
            if "config" in init:
                config = StreamConfig(**init["config"])
            meta: StreamMeta = StreamMeta(**init.get("meta", {}))
            if meta.subject_metadata:
                from limbo_ghost.utils.security import deidentify

                safe = deidentify(meta.subject_metadata)
                log_event(
                    "stream.deidentified",
                    level="info",
                    client_id=safe["subject_id"],
                )
        except (ValueError, KeyError, TypeError) as exc:
            log_event("stream.bad_init", level="warning", reason=str(exc))
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        await websocket.send_json(
            {
                "type": "ready",
                "notice": RESEARCH_NOTICE,
                "fs": cfg.sample_rate,
                "channels": cfg.n_channels,
                "config": {
                    "window_s": config.window_s,
                    "chunk_s": config.chunk_s,
                    "stream_duration_s": config.stream_duration_s,
                },
            }
        )

        try:
            async for snapshot in engine.stream(
                config.chunk_s, config.stream_duration_s
            ):
                snapshot["type"] = "frame"
                await websocket.send_json(snapshot)
        except WebSocketDisconnect:
            log_event("stream.disconnected", stream_state="closed")
        except (RuntimeError, OSError) as exc:
            log_event("stream.error", level="error", reason=str(exc))
            try:
                await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
            except RuntimeError:
                log_event("stream.close_failed", level="warning")
        finally:
            log_event("stream.closed", stream_state="closed")

    return app
