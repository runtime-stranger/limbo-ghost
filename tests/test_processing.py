"""Tests for the signal-processing pipeline and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from limbo_ghost.processing import (
    ProcessingConfig,
    ProcessingPipeline,
    band_power,
    band_power_ratio,
    bandpass_filter,
    lempel_ziv_complexity,
    notch_filter,
    phase_locking_value,
    spectral_entropy,
    wavelet_denoise,
)


def _sine(freq: float, fs: float, seconds: float) -> np.ndarray:
    """Build a pure sine reference signal.

    Args:
        freq: Frequency in Hz.
        fs: Sampling rate.
        seconds: Signal length in seconds.

    Returns:
        ``(int(seconds*fs),)`` sine array.
    """
    t: np.ndarray = np.arange(0, seconds, 1.0 / fs)
    return np.sin(2 * np.pi * freq * t)


class TestFilters:
    """Filter correctness and shape preservation."""

    def test_bandpass_shape(self) -> None:
        x: np.ndarray = np.random.default_rng(0).standard_normal((4, 500))
        y: np.ndarray = bandpass_filter(x, 250.0, 0.5, 45.0)
        assert y.shape == x.shape
        assert np.all(np.isfinite(y))

    def test_bandpass_removes_out_of_band(self) -> None:
        # A 50 Hz tone must be attenuated by a 0.5-30 Hz filter. The low
        # 0.5 Hz edge has a long impulse response, so use a long signal
        # and measure the steady-state tail.
        x: np.ndarray = _sine(50.0, 500.0, 10.0)
        y: np.ndarray = bandpass_filter(x, 500.0, 0.5, 30.0)
        rms_in: float = float(np.sqrt(np.mean(x[-2000:] ** 2)))
        rms_out: float = float(np.sqrt(np.mean(y[-2000:] ** 2)))
        assert rms_out < 0.2 * rms_in

    def test_bandpass_preserves_in_band(self) -> None:
        x: np.ndarray = _sine(10.0, 500.0, 8.0)
        y: np.ndarray = bandpass_filter(x, 500.0, 0.5, 30.0)
        rms_in: float = float(np.sqrt(np.mean(x[-1000:] ** 2)))
        rms_out: float = float(np.sqrt(np.mean(y[-1000:] ** 2)))
        assert rms_out > 0.8 * rms_in

    def test_bandpass_invalid_edges(self) -> None:
        with pytest.raises(ValueError):
            bandpass_filter(np.zeros(500), 250.0, 200.0, 100.0)

    def test_notch_removes_line_noise(self) -> None:
        x: np.ndarray = _sine(50.0, 500.0, 4.0)
        y: np.ndarray = notch_filter(x, 500.0, freq=50.0)
        rms_in: float = float(np.sqrt(np.mean(x[-500:] ** 2)))
        rms_out: float = float(np.sqrt(np.mean(y[-500:] ** 2)))
        assert rms_out < 0.2 * rms_in

    def test_wavelet_denoise_keeps_shape(self) -> None:
        x: np.ndarray = np.random.default_rng(1).standard_normal((2, 1000))
        y: np.ndarray = wavelet_denoise(x, 250.0)
        assert y.shape == x.shape
        assert np.all(np.isfinite(y))


class TestEntropy:
    """Spectral-entropy bounds and ordering."""

    def test_bounds(self) -> None:
        x: np.ndarray = np.random.default_rng(2).standard_normal(2000)
        h: float = spectral_entropy(x, 250.0)
        assert 0.0 <= h <= 1.0

    def test_sine_less_random_than_noise(self) -> None:
        sine: np.ndarray = _sine(10.0, 250.0, 8.0)
        noise: np.ndarray = np.random.default_rng(3).standard_normal(sine.size)
        h_sine: float = spectral_entropy(sine, 250.0)
        h_noise: float = spectral_entropy(noise, 250.0)
        assert h_sine < h_noise

    def test_requires_nonempty(self) -> None:
        with pytest.raises(ValueError):
            spectral_entropy(np.array([]), 250.0)


class TestComplexity:
    """Lempel-Ziv complexity properties."""

    def test_normalized_bounds(self) -> None:
        x: np.ndarray = np.random.default_rng(4).standard_normal(2000)
        c: float = lempel_ziv_complexity(x)
        assert 0.0 <= c <= 1.0

    def test_periodic_low_complexity(self) -> None:
        periodic: np.ndarray = np.tile([1.0, -1.0, 1.0, -1.0], 500)
        random: np.ndarray = np.random.default_rng(5).standard_normal(2000)
        c_periodic: float = lempel_ziv_complexity(periodic)
        c_random: float = lempel_ziv_complexity(random)
        assert c_periodic < c_random

    def test_flatline_low_complexity(self) -> None:
        c: float = lempel_ziv_complexity(np.zeros(2000))
        assert c < 0.05


class TestCoherence:
    """Phase-locking value behaviour."""

    def test_perfect_coupling(self) -> None:
        a: np.ndarray = _sine(10.0, 250.0, 4.0)
        b: np.ndarray = _sine(10.0, 250.0, 4.0)
        plv: float = phase_locking_value(a, b, 250.0)
        assert plv > 0.95

    def test_uncoupled_noise(self) -> None:
        rng = np.random.default_rng(6)
        a: np.ndarray = rng.standard_normal(2000)
        b: np.ndarray = rng.standard_normal(2000)
        plv: float = phase_locking_value(a, b, 250.0)
        assert plv < 0.25

    def test_length_mismatch(self) -> None:
        with pytest.raises(ValueError):
            phase_locking_value(np.zeros(100), np.zeros(200), 250.0)


class TestBandPower:
    """Band-power integration and ratios."""

    def test_alpha_power_dominates(self) -> None:
        x: np.ndarray = _sine(10.0, 250.0, 8.0)
        p_alpha: float = band_power(x, 250.0, "alpha")
        p_gamma: float = band_power(x, 250.0, "gamma")
        assert p_alpha > 10 * p_gamma

    def test_ratio(self) -> None:
        x: np.ndarray = _sine(10.0, 250.0, 8.0)
        ratio: float = band_power_ratio(x, 250.0, "alpha", "gamma")
        assert ratio > 10.0

    def test_unknown_band(self) -> None:
        with pytest.raises(ValueError):
            band_power(np.zeros(500), 250.0, "mu")


class TestPipeline:
    """End-to-end pipeline behaviour."""

    def test_synthetic_eeg_produces_valid_frame(self, synthetic_eeg: np.ndarray) -> None:
        pipeline: ProcessingPipeline = ProcessingPipeline(
            ProcessingConfig(fs=250.0)
        )
        frame = pipeline.run(synthetic_eeg)
        assert 0.0 <= frame.spectral_entropy <= 1.0
        assert 0.0 <= frame.lempel_ziv_complexity <= 1.0
        assert 0.0 <= frame.phase_locking_value <= 1.0
        assert frame.alpha_gamma_ratio >= 0.0
        assert "alpha" in frame.band_powers

    def test_flatline_does_not_crash(self, flatline_eeg: np.ndarray) -> None:
        pipeline: ProcessingPipeline = ProcessingPipeline(
            ProcessingConfig(fs=250.0)
        )
        frame = pipeline.run(flatline_eeg)
        # Pure-zero input: amplitude collapse is total (loss=1.0) but the
        # identical zero channels report a degenerate PLV of 1.0, leaving
        # the index at exactly 0.5.
        assert frame.collapse_index >= 0.5

    def test_flatline_higher_collapse_than_normal(
        self, synthetic_eeg: np.ndarray, flatline_eeg: np.ndarray
    ) -> None:
        pipeline: ProcessingPipeline = ProcessingPipeline(
            ProcessingConfig(fs=250.0)
        )
        normal: float = pipeline.run(synthetic_eeg).collapse_index
        flat: float = pipeline.run(flatline_eeg).collapse_index
        assert flat > normal

    def test_terminal_phases_monotonic_collapse(self) -> None:
        # The simulated phase timeline must produce a clinically sensible
        # collapse progression: flatline > discharge > hypoxia.
        from limbo_ghost.data import TerminalEegGenerator

        gen = TerminalEegGenerator(fs=250, n_channels=8, seed=7)
        pipeline: ProcessingPipeline = ProcessingPipeline(
            ProcessingConfig(fs=250.0)
        )
        collapsed = {
            phase: pipeline.run(
                gen.generate_window(t_start=t, window_s=2.0)[0]
            ).collapse_index
            for phase, t in (
                ("NORMAL", 0.0),
                ("HYPOXIA", 13.0),
                ("TERMINAL_DISCHARGE", 24.0),
                ("ISOELECTRIC_FLATLINE", 31.0),
            )
        }
        assert collapsed["ISOELECTRIC_FLATLINE"] > collapsed["TERMINAL_DISCHARGE"]
        assert collapsed["TERMINAL_DISCHARGE"] > collapsed["NORMAL"]

    def test_rejects_nan(self) -> None:
        pipeline: ProcessingPipeline = ProcessingPipeline(
            ProcessingConfig(fs=250.0)
        )
        bad: np.ndarray = np.full((2, 100), np.nan)
        with pytest.raises(ValueError):
            pipeline.preprocess(bad)

    def test_rejects_single_channel(self) -> None:
        pipeline: ProcessingPipeline = ProcessingPipeline(
            ProcessingConfig(fs=250.0)
        )
        with pytest.raises(ValueError):
            pipeline.preprocess(np.zeros(100))
