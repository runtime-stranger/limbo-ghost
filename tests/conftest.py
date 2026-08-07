"""Shared pytest fixtures for the LIMBO-GHOST test suite."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def synthetic_eeg() -> np.ndarray:
    """Return a realistic (channels, samples) EEG window with alpha+gamma.

    Returns:
        ``(8, 500)`` array at 250 Hz containing 10 Hz alpha and 35 Hz
        gamma rhythms plus Gaussian noise.
    """
    rng: np.random.Generator = np.random.default_rng(0)
    fs: float = 250.0
    t: np.ndarray = np.arange(500) / fs
    base: np.ndarray = (
        2.0 * np.sin(2 * np.pi * 10.0 * t)
        + 0.4 * np.sin(2 * np.pi * 35.0 * t)
    )
    channels: list[np.ndarray] = []
    for _ in range(8):
        channels.append(base + 0.3 * rng.standard_normal(t.size))
    return np.vstack(channels)


@pytest.fixture
def flatline_eeg() -> np.ndarray:
    """Return a numerically silent (isolectric) EEG window.

    Returns:
        ``(8, 500)`` array of zeros.
    """
    return np.zeros((8, 500))
