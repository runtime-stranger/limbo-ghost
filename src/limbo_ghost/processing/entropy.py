"""Disorder / randomness metrics for neural signals.

``spectral_entropy`` is the workhorse: it measures how flat the power
spectrum is across a window. A near-uniform spectrum (high entropy)
indicates noise-dominated signal; a peaked spectrum (low entropy)
indicates structured rhythmic activity. This is the primary "chaos"
indicator for terminal neural decay.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch
from scipy.stats import entropy as scipy_entropy

_Array1D = np.ndarray  # (n_times,)


def spectral_entropy(
    data: _Array1D,
    fs: float,
    nperseg: int | None = None,
    bands: tuple[tuple[float, float], ...] | None = None,
) -> float:
    """Compute the Shannon spectral entropy of a signal window.

    Args:
        data: Single-channel signal window, shape ``(n_times,)``.
        fs: Sampling rate in Hertz.
        nperseg: Welch segment length. Defaults to the power-of-two window
            closest to ``min(len(data), 2 * fs)``.
        bands: Optional list of ``(lo, hi)`` frequency bands in Hz. When
            given, entropy is computed only over the union of these bands.

    Returns:
        Spectral entropy in ``[0, 1]``. ``0`` = fully ordered signal,
        ``1`` = spectrally flat / maximally random.

    Raises:
        ValueError: If ``data`` is empty or ``fs`` is not positive.
    """
    x: _Array1D = np.asarray(data, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("spectral_entropy requires a non-empty signal.")
    if fs <= 0:
        raise ValueError("Sampling rate must be positive.")

    if nperseg is None:
        nperseg = min(256, 1 << int(np.floor(np.log2(x.size))))
    nperseg = int(min(nperseg, x.size))

    freqs: _Array1D
    psd: _Array1D
    freqs, psd = welch(x, fs=fs, nperseg=nperseg, detrend="constant")

    if bands:
        mask: _Array1D = np.zeros_like(freqs, dtype=bool)
        for lo, hi in bands:
            mask |= (freqs >= lo) & (freqs <= hi)
        if not mask.any():
            raise ValueError("No frequency bins matched the requested bands.")
        psd = psd[mask]

    psd = psd[psd > 0]
    if psd.size == 0:
        return 0.0

    psd /= psd.sum()
    value: float = float(scipy_entropy(psd, base=2))
    max_entropy: float = float(np.log2(psd.size))
    if max_entropy == 0:
        return 0.0
    return float(np.clip(value / max_entropy, 0.0, 1.0))


def spectral_entropy_band(
    data: _Array1D,
    fs: float,
    lo: float,
    hi: float,
    nperseg: int | None = None,
) -> float:
    """Spectral entropy restricted to a single frequency band.

    Args:
        data: Single-channel signal window, shape ``(n_times,)``.
        fs: Sampling rate in Hertz.
        lo: Lower band edge in Hz.
        hi: Upper band edge in Hz.
        nperseg: Welch segment length (see :func:`spectral_entropy`).

    Returns:
        Band-limited spectral entropy in ``[0, 1]``.
    """
    return spectral_entropy(data, fs, nperseg=nperseg, bands=((lo, hi),))
