"""Synthetic example recordings, one per scenario, for demos and tests.

These are mathematical imitations of textbook EEG patterns. They contain no
patient data and must not be used as evidence of clinical accuracy.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from limbo_ghost.models.scenario import SCENARIOS


def _noise(rng: np.random.Generator, n: int, fs: float, lo: float, hi: float) -> np.ndarray:
    """Band-limited noise with unit standard deviation."""
    sos = signal.butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, rng.standard_normal(n))
    return y / np.std(y)


def _background(
    rng: np.random.Generator, n: int, fs: float, slope: float, theta_uv: float,
    knee: float = 0.5,
) -> np.ndarray:
    """Aperiodic brain noise: power falls as ``f ** slope``, scaled by its 4-8 Hz part.

    Below ``knee`` hertz the spectrum levels off, as it does in real recordings.
    """
    f = np.fft.rfftfreq(n, 1 / fs)
    gain = np.where(f >= 0.5, np.maximum(f, knee) ** (slope / 2), 0.0)
    spectrum = gain * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    y = np.fft.irfft(spectrum, n)
    theta = np.fft.irfft(np.where((f >= 4) & (f < 8), spectrum, 0), n)
    return y * theta_uv / np.std(theta)


def make_sample(
    scenario: str, fs: float = 250.0, seconds: float = 40.0, n_channels: int = 4, seed: int = 7
) -> np.ndarray:
    """Return a ``(channels, samples)`` synthetic recording in microvolts.

    Raises:
        ValueError: If ``scenario`` is unknown.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'.")
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs

    def rhythm(uv: float, lo: float, hi: float) -> np.ndarray:
        return uv * _noise(rng, n, fs, lo, hi)

    if scenario == "terminal":
        # Waking rhythm slows, surges briefly in gamma, then falls silent.
        awake = 1 / (1 + np.exp((t - 0.25 * seconds) / (0.02 * seconds)))
        fade = 1 / (1 + np.exp((t - 0.5 * seconds) / (0.03 * seconds)))
        surge = np.exp(-(((t - 0.52 * seconds) / (0.03 * seconds)) ** 2))
        core = fade * (
            awake * (_background(rng, n, fs, -1.4, 5) + rhythm(14, 9, 11))
            + (1 - awake) * _background(rng, n, fs, -2.7, 9)
        ) + 14 * surge * rhythm(1, 30, 42)
    elif scenario == "dream":
        # REM: low-voltage mixed theta with saw-tooth trains, no spindles.
        saw = signal.sawtooth(2 * np.pi * 3.2 * t, 0.7) * (np.sin(2 * np.pi * t / 13) > 0.8)
        core = _background(rng, n, fs, -2.2, 6, knee=2.5) + rhythm(4, 4.5, 7) + 4 * saw
    elif scenario == "sleep":
        core = _background(rng, n, fs, -3.2, 7, knee=1.0)
        for c in np.arange(4, seconds - 2, 7.5):
            core += 20 * np.exp(-(((t - c) / 0.45) ** 2)) * np.sin(2 * np.pi * 13.2 * t)
    elif scenario == "epilepsy":
        # 3 Hz spike-and-wave run between ordinary background.
        phase = (3.0 * t) % 1.0
        wave = np.sin(2 * np.pi * phase) + 1.1 * np.exp(-(((phase - 0.12) / 0.035) ** 2))
        run = (t > 0.35 * seconds) & (t < 0.75 * seconds)
        core = _background(rng, n, fs, -1.6, 6) + rhythm(9, 9, 11) + 130 * wave * run
    elif scenario == "anesthesia":
        # Burst suppression: regular bursts separated by silence.
        gate = (np.sin(2 * np.pi * t / 6.0) > 0.35).astype(float)
        gate = np.convolve(gate, np.ones(int(0.2 * fs)) / int(0.2 * fs), mode="same")
        core = gate * (_background(rng, n, fs, -2.6, 9) + rhythm(14, 9, 11))
    elif scenario == "meditation":
        core = _background(rng, n, fs, -1.6, 5) + rhythm(15, 9, 10.5) + rhythm(13, 5, 7)
    else:
        core = _background(rng, n, fs, -1.4, 5) + rhythm(14, 9, 11)

    own = 0.4 if scenario in ("terminal", "anesthesia") else 1.5
    gains = np.linspace(0.85, 1.15, n_channels)
    return np.vstack([g * core + own * _background(rng, n, fs, -1.5, 1) for g in gains])
