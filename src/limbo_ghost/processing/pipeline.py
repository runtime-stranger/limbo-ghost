"""End-to-end signal processing pipeline.

The :class:`ProcessingPipeline` chains filtering, artifact removal, and
feature extraction into a single callable that converts a raw EEG segment
into a :class:`FeatureFrame` — the numerical fingerprint used downstream
by the AI classifier and the dashboard HUD.

The pipeline is stateless per call, so it is safe to invoke from a
streaming WebSocket handler with overlapping windows.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from limbo_ghost.processing.bandpower import band_power, band_power_ratio
from limbo_ghost.processing.coherence import phase_locking_value
from limbo_ghost.processing.complexity import lempel_ziv_complexity
from limbo_ghost.processing.entropy import spectral_entropy
from limbo_ghost.processing.filters import (
    bandpass_filter,
    baseline_wander_removal,
    notch_filter,
    wavelet_denoise,
)

_Array1D = np.ndarray
_Array2D = np.ndarray

# Reference mean-absolute amplitude (uV) of a healthy, artifact-cleaned
# EEG channel. Used to normalize the amplitude-collapse component of the
# collapse index.
REFERENCE_AMPLITUDE_UV: float = 3.0


@dataclass(frozen=True)
class ProcessingConfig:
    """Configuration for a :class:`ProcessingPipeline` instance."""

    fs: float = 250.0
    band_low: float = 0.5
    band_high: float = 45.0
    notch_freq: float = 50.0
    wavelet_denoise_enabled: bool = True
    wavelet: str = "db4"
    baseline_removal_enabled: bool = True
    complexity_threshold: str | float = "median"
    reference_channel: int = 0
    report_bands: tuple[str, ...] = ("delta", "theta", "alpha", "beta", "gamma")


@dataclass
class FeatureFrame:
    """Numerical fingerprint of one processed EEG window."""

    spectral_entropy: float = 0.0
    lempel_ziv_complexity: float = 0.0
    phase_locking_value: float = 0.0
    alpha_gamma_ratio: float = 0.0
    band_powers: dict[str, float] = field(default_factory=dict)
    mean_amplitude_uv: float = 0.0

    def to_dict(self) -> dict[str, float | dict[str, float]]:
        """Serialize to a JSON-safe dictionary."""
        return asdict(self)

    @property
    def collapse_index(self) -> float:
        """Heuristic 0-1 score of terminal neural decay.

        Combines the two strongest clinical markers of terminal collapse:
        functional-connectivity loss (inter-channel phase-locking value
        dropping toward zero) and electrical-amplitude collapse (voltage
        approaching isoelectric silence). Both are measured on the
        *cleaned* signal, so amplifier noise and line hum do not inflate
        the index.

        ``0`` = healthy rhythmic activity; ``1`` = isoelectric flatline.
        """
        amplitude_loss: float = float(
            np.clip(1.0 - self.mean_amplitude_uv / REFERENCE_AMPLITUDE_UV, 0.0, 1.0)
        )
        connectivity_loss: float = 1.0 - self.phase_locking_value
        return float(np.clip(0.5 * amplitude_loss + 0.5 * connectivity_loss, 0.0, 1.0))


class ProcessingPipeline:
    """Stateless filter + metric extraction pipeline for EEG windows."""

    def __init__(self, config: ProcessingConfig | None = None) -> None:
        """Initialize the pipeline.

        Args:
            config: Processing configuration; defaults to
                :class:`ProcessingConfig`.
        """
        self.config: ProcessingConfig = config or ProcessingConfig()

    def preprocess(self, data: _Array2D) -> _Array2D:
        """Clean a multichannel segment: denoise, filter, baseline-correct.

        Args:
            data: ``(n_channels, n_times)`` raw EEG segment in microvolts.

        Returns:
            Cleaned segment with the same shape.

        Raises:
            ValueError: If ``data`` is not a 2D array or has fewer than
                two channels.
        """
        x: _Array2D = np.atleast_2d(np.asarray(data, dtype=np.float64))
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("preprocess expects a (n_channels, n_times) array.")
        if not np.all(np.isfinite(x)):
            raise ValueError("Signal contains infs or NaNs.")
        # Isoelectric / near-zero segments are a legitimate clinical phase;
        # wavelet thresholding on all-zero data produces NaNs, so return
        # the segment untouched when the amplitude is numerically silent.
        if float(np.max(np.abs(x))) < 1e-9:
            return x
        c = self.config
        if c.wavelet_denoise_enabled:
            x = wavelet_denoise(x, fs=c.fs, wavelet=c.wavelet)
        x = bandpass_filter(x, fs=c.fs, low_freq=c.band_low, high_freq=c.band_high)
        x = notch_filter(x, fs=c.fs, freq=c.notch_freq)
        if c.baseline_removal_enabled:
            x = baseline_wander_removal(x, fs=c.fs)
        return x

    def extract_features(self, clean: _Array2D) -> FeatureFrame:
        """Compute all metrics from a cleaned multichannel segment.

        Args:
            clean: ``(n_channels, n_times)`` preprocessed EEG segment.

        Returns:
            A populated :class:`FeatureFrame`.
        """
        c = self.config
        ref: int = int(min(max(c.reference_channel, 0), clean.shape[0] - 1))
        other: int = 1 if ref == 0 else 0
        ref_sig: _Array1D = clean[ref]
        other_sig: _Array1D = clean[other]

        frame = FeatureFrame()
        frame.spectral_entropy = spectral_entropy(ref_sig, c.fs)
        frame.lempel_ziv_complexity = lempel_ziv_complexity(
            ref_sig, threshold=c.complexity_threshold
        )
        frame.phase_locking_value = phase_locking_value(
            ref_sig, other_sig, c.fs, c.band_low, c.band_high
        )
        frame.band_powers = {
            name: band_power(ref_sig, c.fs, name)
            for name in c.report_bands
        }
        frame.alpha_gamma_ratio = band_power_ratio(
            ref_sig, c.fs, "alpha", "gamma"
        ) if band_power(ref_sig, c.fs, "gamma") > 0 else 0.0
        frame.mean_amplitude_uv = float(np.mean(np.abs(ref_sig)))
        return frame

    def run(self, data: _Array2D) -> FeatureFrame:
        """Clean a segment and extract its feature frame in one call.

        Args:
            data: ``(n_channels, n_times)`` raw EEG segment.

        Returns:
            :class:`FeatureFrame` for the segment.
        """
        clean: _Array2D = self.preprocess(data)
        return self.extract_features(clean)
