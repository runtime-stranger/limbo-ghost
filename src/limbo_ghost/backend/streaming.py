"""Real-time analysis engine and WebSocket streaming handler.

The engine wires the simulated LSL data source, the processing pipeline,
the ONNX reconstruction model, and the phase classifier into a single
loop that emits a JSON feature frame per chunk:

    EEG window -> preprocess -> features -> reconstruct -> classify
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from limbo_ghost.data import TerminalEegGenerator
from limbo_ghost.models import PhaseClassifier
from limbo_ghost.models.onnx_export import OnnxInferenceEngine
from limbo_ghost.processing import FeatureFrame, ProcessingConfig, ProcessingPipeline
from limbo_ghost.utils.logger import log_event

logger = logging.getLogger(__name__)


class RealtimeEngine:
    """End-to-end real-time analyzer: generator -> metrics -> AI.

    Args:
        fs: Sampling rate in Hertz.
        n_channels: Number of channels in the simulated stream.
        window_s: Analysis window length (seconds).
        seed: RNG seed for the waveform generator.
        model_path: Optional path to a trained ONNX artifact. When
            unavailable, reconstruction metrics are reported as ``None``
            and the system degrades gracefully.
    """

    def __init__(
        self,
        fs: float = 250.0,
        n_channels: int = 8,
        window_s: float = 2.0,
        seed: int = 42,
        model_path: str | None = None,
    ) -> None:
        """Initialize the engine.

        Args:
            fs: Sampling rate.
            n_channels: Channel count.
            window_s: Analysis window length.
            seed: Generator RNG seed.
            model_path: Optional ONNX artifact path.
        """
        self.fs: float = fs
        self.n_channels: int = n_channels
        self.window_s: float = window_s
        self.window_samples: int = int(window_s * fs)
        self.generator: TerminalEegGenerator = TerminalEegGenerator(
            fs=fs, n_channels=n_channels, seed=seed
        )
        self.pipeline: ProcessingPipeline = ProcessingPipeline(
            ProcessingConfig(fs=fs)
        )
        self.reconstructor: OnnxInferenceEngine | None = None
        if model_path:
            try:
                self.reconstructor = OnnxInferenceEngine(model_path)
            except RuntimeError as exc:
                log_event("engine.reconstructor_unavailable", level="warning", reason=str(exc))
        self.classifier: PhaseClassifier | None = None
        self._elapsed: float = 0.0

    def attach_classifier(self, classifier: PhaseClassifier) -> None:
        """Attach a trained phase classifier to the engine.

        Args:
            classifier: A :class:`PhaseClassifier` in eval mode.
        """
        self.classifier = classifier

    def _feature_vector(self, frame: FeatureFrame) -> np.ndarray:
        """Build the classifier feature vector from a frame.

        Args:
            frame: Computed feature frame.

        Returns:
            ``(n_features,)`` array.
        """
        return np.array(
            [
                frame.spectral_entropy,
                frame.lempel_ziv_complexity,
                frame.phase_locking_value,
                min(frame.alpha_gamma_ratio, 1e3),
                frame.mean_amplitude_uv,
                frame.collapse_index,
            ],
            dtype=np.float32,
        )

    def analyze(self, t_start: float) -> dict[str, Any]:
        """Analyze a single window and return a JSON-safe snapshot.

        Args:
            t_start: Window start time in simulated seconds.

        Returns:
            A feature snapshot including optional AI reconstruction.
        """
        waveform, phase = self.generator.generate_window(t_start, self.window_s)
        frame: FeatureFrame = self.pipeline.run(waveform)

        snapshot: dict[str, Any] = frame.to_dict()
        snapshot["phase"] = phase
        snapshot["collapse_index"] = frame.collapse_index

        if self.reconstructor is not None:
            try:
                mono: np.ndarray = waveform[0:1, : self.window_samples]
                reconstructed, latency = self.reconstructor.reconstruct_with_latency(mono)
                snapshot["reconstructed"] = reconstructed.ravel().tolist()
                snapshot["reconstruct_latency_ms"] = round(latency, 3)
                snapshot["reconstruct_quality"] = None
            except ValueError as exc:
                log_event("engine.reconstruct_error", level="warning", reason=str(exc))
                snapshot["reconstructed"] = None
                snapshot["reconstruct_latency_ms"] = None
        else:
            snapshot["reconstructed"] = None
            snapshot["reconstruct_latency_ms"] = None

        if self.classifier is not None:
            import torch

            from limbo_ghost.models import PHASE_LABELS

            with torch.inference_mode():
                w = torch.from_numpy(waveform[0:1, : self.window_samples]).float().unsqueeze(1)
                f = torch.from_numpy(self._feature_vector(frame)).unsqueeze(0)
                logits = self.classifier(w, f)
                probs = torch.softmax(logits, dim=-1)[0]
                idx = int(torch.argmax(probs))
                snapshot["predicted_phase"] = PHASE_LABELS[idx]
                snapshot["phase_probs"] = {
                    PHASE_LABELS[i]: round(float(probs[i]), 4)
                    for i in range(len(PHASE_LABELS))
                }
        else:
            snapshot["predicted_phase"] = phase
            snapshot["phase_probs"] = None

        snapshot["t"] = round(t_start, 3)
        return snapshot

    async def stream(
        self,
        chunk_s: float,
        stream_duration_s: float,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield snapshots for the requested duration.

        Args:
            chunk_s: Seconds between windows (step size).
            stream_duration_s: Total duration of the simulated stream.

        Yields:
            One snapshot per step.

        Raises:
            asyncio.CancelledError: Propagated when the client disconnects.
        """
        n_steps: int = max(1, int(stream_duration_s / chunk_s))
        for step in range(n_steps):
            t_start: float = step * chunk_s
            snapshot: dict[str, Any] = await asyncio.to_thread(self.analyze, t_start)
            await asyncio.sleep(0.0)
            yield snapshot
