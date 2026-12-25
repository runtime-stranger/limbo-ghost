"""Mock Lab Streaming Layer (LSL) terminal-EEG simulator.

Streams realistic simulated multichannel EEG over the LSL protocol using
``pylsl``. The generator walks through the clinical phases (NORMAL ->
HYPOXIA -> TERMINAL_DISCHARGE -> ISOELECTRIC_FLATLINE) and injects the
artifacts found in real terminal recordings: muscle twitch, baseline
wander, 50/60 Hz line noise, and terminal voltage drop.

A deterministic seed makes every run reproducible for CI and demos.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from limbo_ghost.models import PHASE_LABELS

if TYPE_CHECKING:
    from typing_extensions import Self

logger = logging.getLogger(__name__)

_Array1D = np.ndarray
_Array2D = np.ndarray


@dataclass(frozen=True)
class ArtifactConfig:
    """Amplitude scales for each injected artifact class."""

    line_noise_uv: float = 5.0
    muscle_twitch_uv: float = 25.0
    baseline_drift_uv: float = 30.0
    noise_floor_uv: float = 2.0
    terminal_voltage_drop_rate: float = 0.5


@dataclass(frozen=True)
class PhaseScheduler:
    """Schedules the phase timeline of the simulated recording."""

    phase_durations_s: tuple[float, float, float, float] = (12.0, 10.0, 6.0, 8.0)

    def phase_for(self, t: float) -> str:
        """Return the phase label active at time ``t``.

        Args:
            t: Elapsed simulated time in seconds.

        Returns:
            One of :data:`PHASE_LABELS`.
        """
        acc: float = 0.0
        for label, duration in zip(PHASE_LABELS, self.phase_durations_s, strict=True):
            acc += duration
            if t < acc:
                return label
        return PHASE_LABELS[-1]


class TerminalEegGenerator:
    """Stateless generator of one multichannel terminal-EEG window."""

    def __init__(
        self,
        fs: float = 250.0,
        n_channels: int = 8,
        artifacts: ArtifactConfig | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialize the waveform generator.

        Args:
            fs: Sampling rate in Hertz.
            n_channels: Number of simulated EEG channels.
            artifacts: Artifact amplitude configuration.
            seed: RNG seed for reproducible simulation.
        """
        if fs <= 0:
            raise ValueError("Sampling rate must be positive.")
        if n_channels < 2:
            raise ValueError("At least two channels are required.")
        self.fs: float = fs
        self.n_channels: int = n_channels
        self.artifacts: ArtifactConfig = artifacts or ArtifactConfig()
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.phase_scheduler: PhaseScheduler = PhaseScheduler()

    def _base_waveform(self, t: _Array1D, phase: str) -> _Array2D:
        """Generate phase-dependent rhythmic structure.

        Args:
            t: Time axis in seconds.
            phase: Active phase label.

        Returns:
            ``(n_channels, n_times)`` clean oscillatory signal.
        """
        channels: list[_Array1D] = []
        for _ in range(self.n_channels):
            phase_shift: float = self.rng.uniform(0, 2 * np.pi)
            if phase == "NORMAL":
                rhythm: _Array1D = (
                    8.0 * np.sin(2 * np.pi * 10.0 * t + phase_shift)
                    + 3.0 * np.sin(2 * np.pi * 20.0 * t + phase_shift * 2)
                )
            elif phase == "HYPOXIA":
                rhythm = (
                    12.0 * np.sin(2 * np.pi * 4.0 * t + phase_shift)
                    + 2.0 * np.sin(2 * np.pi * 9.0 * t + phase_shift * 2)
                )
            elif phase == "TERMINAL_DISCHARGE":
                env: _Array1D = np.exp(-np.abs(t - t.mean()) / 1.5)
                rhythm = env * (
                    15.0 * np.sin(2 * np.pi * 38.0 * t + phase_shift)
                    + 8.0 * np.sin(2 * np.pi * 24.0 * t + phase_shift * 3)
                )
            else:  # ISOELECTRIC_FLATLINE
                rhythm = 0.2 * np.sin(2 * np.pi * 1.0 * t + phase_shift)
            channels.append(rhythm)
        return np.vstack(channels)

    def _add_artifacts(self, signal: _Array2D, t: _Array1D) -> _Array2D:
        """Inject realistic artifacts into the clean waveform.

        Args:
            signal: ``(n_channels, n_times)`` clean waveform.
            t: Time axis in seconds.

        Returns:
            Corrupted ``(n_channels, n_times)`` waveform.
        """
        cfg = self.artifacts
        n_samples: int = signal.shape[1]
        out: _Array2D = signal.copy()

        # Line noise (50/60 Hz) + broadband noise floor.
        line: _Array1D = cfg.line_noise_uv * np.sin(2 * np.pi * 50.0 * t)
        noise: _Array2D = cfg.noise_floor_uv * self.rng.standard_normal(
            (self.n_channels, n_samples)
        )

        # Baseline wander (slow sinusoid).
        wander_freq: float = self.rng.uniform(0.1, 0.3)
        baseline: _Array1D = cfg.baseline_drift_uv * np.sin(
            2 * np.pi * wander_freq * t
        )

        # Muscle twitch: sparse high-amplitude transient on one channel.
        twitch_mask: _Array1D = self.rng.random(n_samples) < 0.004
        twitch: _Array1D = (
            cfg.muscle_twitch_uv * twitch_mask.astype(np.float64)
        )

        out += noise + line[np.newaxis, :] + baseline[np.newaxis, :]
        out[0] += twitch
        return out

    def generate_window(self, t_start: float, window_s: float = 2.0) -> tuple[_Array2D, str]:
        """Generate one corrupted EEG window for the given time offset.

        Args:
            t_start: Start time of the window in simulated seconds.
            window_s: Window length in seconds.

        Returns:
            ``(waveform, phase)`` with ``waveform`` shape
            ``(n_channels, n_samples)`` and ``phase`` a :data:`PHASE_LABELS`
            value.
        """
        n_samples: int = int(window_s * self.fs)
        t: _Array1D = t_start + np.arange(n_samples) / self.fs
        phase: str = self.phase_scheduler.phase_for(t_start)
        clean: _Array2D = self._base_waveform(t, phase)
        return self._add_artifacts(clean, t), phase


class TerminalLslStream:
    """Push simulated terminal-EEG windows onto the LSL network layer."""

    def __init__(
        self,
        fs: float = 250.0,
        n_channels: int = 8,
        chunk_s: float = 0.5,
        stream_name: str = "LIMBO-GHOST-EEG",
        source_id: str = "limbo-ghost-sim",
        seed: int | None = None,
    ) -> None:
        """Initialize the LSL outlet.

        Args:
            fs: Sampling rate in Hertz.
            n_channels: Number of simulated channels.
            chunk_s: Samples pushed per iteration (seconds).
            stream_name: LSL stream name.
            source_id: LSL source identifier.
            seed: RNG seed for reproducible simulation.
        """
        try:
            from pylsl import StreamInfo, StreamOutlet
        except ImportError as exc:
            raise RuntimeError(
                "pylsl is required for LSL streaming. "
                "Install with: pip install pylsl"
            ) from exc

        self.fs: float = fs
        self.n_channels: int = n_channels
        self.chunk_samples: int = int(chunk_s * fs)
        self.generator = TerminalEegGenerator(
            fs=fs, n_channels=n_channels, seed=seed
        )
        info = StreamInfo(stream_name, "EEG", n_channels, fs, "float32", source_id)
        info.desc().append_child_value("channels", str(n_channels))
        self.outlet: StreamOutlet = StreamOutlet(info)
        self._elapsed: float = 0.0

    def push_chunk(self) -> str:
        """Generate and push the next chunk onto the LSL stream.

        Returns:
            The active phase label for the chunk.

        Raises:
            RuntimeError: If the LSL outlet has lost its connection.
        """
        window, phase = self.generator.generate_window(
            self._elapsed, window_s=self.chunk_samples / self.fs
        )
        chunk: _Array2D = window[:, : self.chunk_samples].astype(np.float32)
        try:
            self.outlet.push_chunk(chunk.T.tolist())
        except Exception as exc:
            raise RuntimeError(f"LSL push failed: {exc}") from exc
        self._elapsed += self.chunk_samples / self.fs
        return phase

    def run_for(self, duration_s: float) -> Iterator[str]:
        """Stream chunks until the requested simulated duration elapses.

        Args:
            duration_s: Total simulated time to stream (seconds).

        Yields:
            The phase label of each pushed chunk.
        """
        deadline: float = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            yield self.push_chunk()
            time.sleep(0.005)

    def __enter__(self) -> Self:
        """Context-manager entry; returns ``self``."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Context-manager exit; best-effort release of the outlet.

        Modern ``pylsl`` releases the outlet on garbage collection; there
        is no explicit ``close_stream`` API.
        """
        from limbo_ghost.utils.logger import log_event

        self.outlet = None  # type: ignore[assignment]
        log_event("lsl.stream_closed")
