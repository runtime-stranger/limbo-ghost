"""FastAPI application factory for the LIMBO-GHOST backend.

Exposes:
    * ``GET /api/health``          - liveness + model status.
    * ``POST /api/reconstruct``    - batch ONNX reconstruction.
    * ``POST /api/features``       - synchronous feature extraction.
    * ``POST /api/analyze-upload`` - full analysis of an uploaded recording.
    * ``/api/uploads``             - chunked, resumable upload of files that belong together.
    * ``GET /api/demo/{scenario}`` - the same analysis on a synthetic example.
    * ``WS /ws/eeg-stream``        - real-time streaming analysis.

Every HTTP endpoint enforces the ``X-API-Key`` header when the API key is
configured; the WebSocket endpoint validates the header at upgrade time.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from limbo_ghost.backend.intake import analyse_files
from limbo_ghost.backend.report import RESEARCH_NOTICE, analyse_recording, analyse_sample
from limbo_ghost.backend.schemas import (
    AnalyzeResponse,
    FeatureResponse,
    HealthResponse,
    ReconstructRequest,
    ReconstructResponse,
    StreamConfig,
    StreamMeta,
    UploadPlan,
)
from limbo_ghost.backend.security import (
    authorize_request,
    authorize_websocket,
    install_security_middleware,
)
from limbo_ghost.backend.streaming import RealtimeEngine
from limbo_ghost.backend.uploads import UploadError, UploadStore, safe_name
from limbo_ghost.data.recording import SUPPORTED, RecordingError, open_recording
from limbo_ghost.data.scenario_samples import SPECIAL
from limbo_ghost.models.onnx_export import OnnxInferenceEngine
from limbo_ghost.models.scenario import SCENARIOS
from limbo_ghost.processing import ProcessingConfig, ProcessingPipeline
from limbo_ghost.utils.config import Settings
from limbo_ghost.utils.logger import configure_logging, log_event

logger = logging.getLogger(__name__)

# Largest accepted recording.
MAX_UPLOAD_MB: int = 10 * 1024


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
    install_security_middleware(
        app,
        cfg.api_key,
        cfg.cors_origin_list,
        per_minute=cfg.rate_limit_per_minute,
        max_body=(MAX_UPLOAD_MB + 1) * 1024 * 1024,
    )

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

    def _reconstruct(preview: np.ndarray) -> list[float] | None:
        """Denoise the start of the first channel with the ONNX model, if loaded."""
        if reconstructor is None:
            return None
        window = preview[: reconstructor.window_len]
        window = np.pad(window, (0, max(0, 64 - len(window))))
        try:
            out = reconstructor.reconstruct(window[np.newaxis, :].astype(np.float32)).ravel()
        except (RuntimeError, ValueError) as exc:
            log_event("analyze.reconstruct_failed", level="warning", reason=str(exc))
            return None
        return [round(float(v), 6) for v in out[:: max(1, len(out) // 1200)]]

    @app.post(
        "/api/analyze-upload",
        response_model=AnalyzeResponse,
        tags=["analysis"],
        dependencies=[auth],
    )
    async def analyze_upload(
        file: UploadFile = File(...),
        fs_hint: float = Form(250.0),
        title: str = Form(""),
        category: str = Form("auto"),
    ) -> dict[str, Any]:
        """Scan an uploaded EEG recording of any length and narrate what it holds."""
        if file.size and file.size > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(
                status_code=413, detail=f"Dosya çok büyük (en fazla {MAX_UPLOAD_MB // 1024} GB)."
            )
        name = Path((file.filename or "upload").replace("\\", "/")).name

        def work() -> dict[str, Any]:
            if Path(name).suffix.lower() in SUPPORTED:
                # The upload is spooled to disk; EDF, BDF and large NPY are read block by block.
                rec = open_recording(file.file, name, fs_hint)
                return analyse_recording(rec, name, title, category, _reconstruct)
            with tempfile.TemporaryDirectory(prefix="limbo_") as tmp:
                safe = safe_name(name)
                with (Path(tmp) / safe).open("wb") as out:
                    shutil.copyfileobj(file.file, out, 1 << 20)
                report = analyse_files(tmp, [safe], fs_hint, title, category, _reconstruct)
            if report.get("no_signal"):
                raise RecordingError("Belgede ölçülebilecek bir EEG çizgisi bulunamadı.")
            return report

        return await _analysed(work)

    async def _analysed(work: Any) -> dict[str, Any]:
        """Run an analysis off the event loop and turn failures into clear answers."""
        try:
            return await run_in_threadpool(work)
        except RecordingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except UploadError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        except (ValueError, ArithmeticError, MemoryError) as exc:
            log_event("analyze.failed", level="warning", reason=type(exc).__name__)
            raise HTTPException(
                status_code=400, detail="Sinyal işlenemedi; dosya bozuk ya da alışılmadık olabilir."
            ) from exc

    store = UploadStore()

    @app.post("/api/uploads", tags=["analysis"], dependencies=[auth])
    def start_upload(plan: UploadPlan) -> dict[str, Any]:
        """Open a resumable upload for files that form one recording (10 GB in total)."""
        try:
            key = store.create([(f.name, f.size) for f in plan.files])
            return {"id": key, "received": store.received(key)}
        except UploadError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    @app.get("/api/uploads/{key}", tags=["analysis"], dependencies=[auth])
    def upload_state(key: str) -> dict[str, Any]:
        """Tell how many bytes of each file have arrived."""
        try:
            return {"id": key, "received": store.received(key)}
        except UploadError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    @app.put("/api/uploads/{key}/{index}", tags=["analysis"], dependencies=[auth])
    @app.state.limiter.exempt
    async def upload_piece(
        key: str, index: int, request: Request, offset: int = 0,
    ) -> dict[str, int]:
        """Append one piece of a file (raw body) at ``offset``."""
        try:
            return {"received": await store.append(key, index, offset, request.stream())}
        except UploadError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    @app.post("/api/uploads/{key}/analyze", tags=["analysis"], dependencies=[auth])
    async def analyze_pieces(
        key: str,
        fs_hint: float = Form(250.0),
        title: str = Form(""),
        category: str = Form("auto"),
    ) -> dict[str, Any]:
        """Analyse a complete upload. Unused uploads are deleted after a day."""

        def work() -> dict[str, Any]:
            root, names = store.finished(key)
            return analyse_files(root, names, fs_hint, title, category, _reconstruct)

        return await _analysed(work)

    @app.delete("/api/uploads/{key}", tags=["analysis"], dependencies=[auth])
    def drop_upload(key: str) -> dict[str, bool]:
        """Delete an upload."""
        try:
            store.drop(key)
        except UploadError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
        return {"ok": True}

    @app.get(
        "/api/demo/{scenario}",
        response_model=AnalyzeResponse,
        tags=["analysis"],
        dependencies=[auth],
    )
    def demo(
        scenario: str, category: str = "auto", seed: int = Query(7, ge=0, le=9999),
    ) -> dict[str, Any]:
        """Analyse a synthetic example recording through the real pipeline."""
        if scenario not in SCENARIOS + SPECIAL:
            raise HTTPException(status_code=404, detail="Bilinmeyen örnek.")
        try:
            return analyse_sample(scenario, category, seed)
        except RecordingError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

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

    # Serve frontend (for local demo / full-stack deploy)
    frontend_dir = Path(__file__).resolve().parents[3] / "frontend"
    if frontend_dir.exists():
        @app.get("/", include_in_schema=False)
        async def root() -> FileResponse:
            return FileResponse(frontend_dir / "index.html")

        app.mount("/static", StaticFiles(directory=str(frontend_dir), html=True), name="static")

    return app
