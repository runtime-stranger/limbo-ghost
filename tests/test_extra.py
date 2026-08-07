"""Additional coverage tests for streaming engine, LSL, and edge cases."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from limbo_ghost.backend.streaming import RealtimeEngine
from limbo_ghost.data import TerminalEegGenerator, TerminalLslStream
from limbo_ghost.models import DenoisingAutoencoder, export_model_to_onnx
from limbo_ghost.processing import (
    ProcessingConfig,
    ProcessingPipeline,
    band_power,
    phase_locking_value_matrix,
    spectral_entropy_band,
)
from limbo_ghost.utils.logger import log_event


class TestStreamingEngine:
    """Realtime engine end-to-end behaviour."""

    def test_analyze_returns_snapshot(self) -> None:
        engine: RealtimeEngine = RealtimeEngine(fs=250, n_channels=8, window_s=1.0, seed=1)
        snap = engine.analyze(0.0)
        assert snap["phase"] in ("NORMAL", "HYPOXIA", "TERMINAL_DISCHARGE", "ISOELECTRIC_FLATLINE")
        assert 0.0 <= snap["spectral_entropy"] <= 1.0
        assert "collapse_index" in snap

    def test_analyze_with_reconstructor(self, tmp_path) -> None:
        model: DenoisingAutoencoder = DenoisingAutoencoder(window_len=512, seed=0)
        path = export_model_to_onnx(model, str(tmp_path / "dae.onnx"), window_len=512)
        engine: RealtimeEngine = RealtimeEngine(
            fs=250, n_channels=8, window_s=2.0, seed=1, model_path=str(path)
        )
        snap = engine.analyze(0.0)
        assert snap["reconstructed"] is not None
        assert snap["reconstruct_latency_ms"] is not None

    def test_analyze_graceful_without_reconstructor(self) -> None:
        engine: RealtimeEngine = RealtimeEngine(fs=250, n_channels=8, window_s=2.0, seed=1)
        snap = engine.analyze(0.0)
        assert snap["reconstructed"] is None
        assert snap["predicted_phase"] == snap["phase"]

    def test_stream_yields_frames(self) -> None:
        async def collect() -> list:
            engine: RealtimeEngine = RealtimeEngine(fs=250, n_channels=8, window_s=1.0, seed=1)
            frames = []
            async for snap in engine.stream(chunk_s=0.25, stream_duration_s=0.75):
                frames.append(snap)
            return frames

        frames = asyncio.run(collect())
        assert len(frames) == 3

    def test_bad_model_path_falls_back(self) -> None:
        engine: RealtimeEngine = RealtimeEngine(
            fs=250, n_channels=8, window_s=1.0, seed=1,
            model_path="does/not/exist.onnx",
        )
        assert engine.reconstructor is None


class TestLsl:
    """LSL stream wrapper behaviour."""

    def test_generator_variants(self) -> None:
        gen: TerminalEegGenerator = TerminalEegGenerator(fs=128, n_channels=4, seed=2)
        for t_start in (0.0, 14.0, 24.0, 30.0):
            w, phase = gen.generate_window(t_start=t_start, window_s=1.0)
            assert w.shape == (4, 128)
            assert isinstance(phase, str)

    def test_stream_outlet_push(self) -> None:
        stream: TerminalLslStream = TerminalLslStream(
            fs=100, n_channels=4, chunk_s=0.5, seed=3
        )
        phase = stream.push_chunk()
        assert phase in ("NORMAL", "HYPOXIA", "TERMINAL_DISCHARGE", "ISOELECTRIC_FLATLINE")
        assert stream._elapsed == 0.5
        stream.outlet = None  # type: ignore[assignment]


class TestMoreMetrics:
    """Edge cases for metric functions."""

    def test_phase_locking_matrix(self) -> None:
        rng = np.random.default_rng(0)
        data = rng.standard_normal((4, 2000))
        matrix = phase_locking_value_matrix(data, 250.0)
        assert matrix.shape == (4, 4)
        assert np.allclose(matrix, matrix.T)
        assert np.allclose(np.diag(matrix), 1.0)

    def test_phase_locking_matrix_single_channel(self) -> None:
        with pytest.raises(ValueError):
            phase_locking_value_matrix(np.zeros((1, 500)), 250.0)

    def test_spectral_entropy_band(self) -> None:
        rng = np.random.default_rng(1)
        x = rng.standard_normal(2000)
        h = spectral_entropy_band(x, 250.0, 8.0, 13.0)
        assert 0.0 <= h <= 1.0

    def test_band_power_explicit_band(self) -> None:
        x = np.sin(2 * np.pi * 10 * np.arange(0, 4, 1 / 250.0))
        p = band_power(x, 250.0, (8.0, 13.0))
        assert p > 0.0

    def test_pipeline_multiple_channels(self) -> None:
        rng = np.random.default_rng(2)
        data = rng.standard_normal((16, 1000))
        pipeline = ProcessingPipeline(ProcessingConfig(fs=250.0))
        frame = pipeline.run(data)
        assert 0.0 <= frame.spectral_entropy <= 1.0

    def test_logger_drops_unsafe_fields(self) -> None:
        # Should not raise even with arbitrary fields.
        log_event("test.event", level="debug", unsafe_field="PII-secret", latency_ms=1.0)
