"""Canonical EEG band-power computations.

``band_power_ratio`` computes the ratio of spectral power between two
canonical frequency bands (Delta 0.5-4, Theta 4-8, Alpha 8-13,
Beta 13-30, Gamma 30-45 Hz). The Alpha/Gamma surge followed by collapse is
one of the candidate neural signatures of the terminal discharge.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

_Array1D = np.ndarray  # (n_times,)

# Canonical EEG frequency bands in Hz.
BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def band_power(
    data: _Array1D,
    fs: float,
    band: str | tuple[float, float],
    nperseg: int | None = None,
) -> float:
    """Integrate the power spectral density over a single band.

    Args:
        data: Single-channel signal, shape ``(n_times,)``.
        fs: Sampling rate in Hertz.
        band: Band name from :data:`BANDS` (e.g. ``"alpha"``) or an
            explicit ``(lo, hi)`` tuple in Hz.
        nperseg: Welch segment length.

    Returns:
        Integrated band power in microvolt-squared (same units as input
        squared).

    Raises:
        ValueError: If the band name is unknown or data is empty.
    """
    x: _Array1D = np.asarray(data, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("band_power requires a non-empty signal.")

    if isinstance(band, str):
        if band not in BANDS:
            raise ValueError(f"Unknown band '{band}'. Choose from {sorted(BANDS)}.")
        lo, hi = BANDS[band]
    else:
        lo, hi = band

    if nperseg is None:
        nperseg = min(256, 1 << int(np.floor(np.log2(x.size))))
    nperseg = int(min(nperseg, x.size))

    freqs, psd = welch(x, fs=fs, nperseg=nperseg, detrend="constant")
    mask: np.ndarray = (freqs >= lo) & (freqs <= hi)
    if not mask.any():
        return 0.0
    df: float = float(np.median(np.diff(freqs)))
    return float(np.trapezoid(psd[mask], dx=df))


def band_power_ratio(
    data: _Array1D,
    fs: float,
    numerator: str | tuple[float, float],
    denominator: str | tuple[float, float],
    nperseg: int | None = None,
) -> float:
    """Ratio of spectral power between two bands.

    Args:
        data: Single-channel signal, shape ``(n_times,)``.
        fs: Sampling rate in Hertz.
        numerator: Band name or ``(lo, hi)`` tuple for the numerator.
        denominator: Band name or ``(lo, hi)`` tuple for the denominator.
        nperseg: Welch segment length.

    Returns:
        ``power(numerator) / power(denominator)``.

    Raises:
        ZeroDivisionError: If the denominator band has zero power.
    """
    num: float = band_power(data, fs, numerator, nperseg=nperseg)
    den: float = band_power(data, fs, denominator, nperseg=nperseg)
    if den == 0.0:
        raise ZeroDivisionError(
            f"Denominator band {denominator} has zero power; cannot form a ratio."
        )
    return num / den


def band_power_profile(
    data: _Array1D,
    fs: float,
    nperseg: int | None = None,
) -> dict[str, float]:
    """Return the power of every canonical band as a dictionary.

    Args:
        data: Single-channel signal, shape ``(n_times,)``.
        fs: Sampling rate in Hertz.
        nperseg: Welch segment length.

    Returns:
        Mapping of band name to integrated power.
    """
    return {
        name: band_power(data, fs, name, nperseg=nperseg)
        for name in BANDS
    }
