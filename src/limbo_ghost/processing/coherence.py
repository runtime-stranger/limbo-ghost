"""Inter-channel phase coupling metrics.

``phase_locking_value`` (PLV) measures how consistently the instantaneous
phase difference between two channels is locked to a fixed value across a
window. During functional neural decay, cross-channel phase consistency
collapses; the transient surge in coherence right before electrical
silence is a hypothesized signature of the terminal discharge.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

_Array2D = np.ndarray  # (n_channels, n_times)
_Array1D = np.ndarray  # (n_times,)


def _instantaneous_phase(x: _Array1D) -> _Array1D:
    """Return the unwrapped instantaneous phase via the Hilbert transform.

    Args:
        x: Single-channel signal.

    Returns:
        Instantaneous phase array, shape ``(n_times,)``.
    """
    analytic = hilbert(np.asarray(x, dtype=np.float64))
    return np.angle(analytic)


def phase_locking_value(
    data_a: _Array1D,
    data_b: _Array1D,
    fs: float,
    low_freq: float = 0.5,
    high_freq: float = 45.0,
) -> float:
    """Compute the phase-locking value between two channels.

    Args:
        data_a: Channel A signal, shape ``(n_times,)``.
        data_b: Channel B signal, shape ``(n_times,)``.
        fs: Sampling rate in Hertz.
        low_freq: Lower band edge (Hz) applied before phase extraction.
        high_freq: Upper band edge (Hz) applied before phase extraction.

    Returns:
        PLV in ``[0, 1]``. ``0`` = fully uncoupled phases,
        ``1`` = perfectly phase-locked.

    Raises:
        ValueError: If channel lengths differ or are empty.
    """
    a: _Array1D = np.asarray(data_a, dtype=np.float64).ravel()
    b: _Array1D = np.asarray(data_b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError(
            f"Channel length mismatch: {a.size} vs {b.size}."
        )
    if a.size == 0:
        raise ValueError("phase_locking_value requires non-empty signals.")

    from limbo_ghost.processing.filters import bandpass_filter

    a_f = bandpass_filter(a, fs, low_freq, high_freq)
    b_f = bandpass_filter(b, fs, low_freq, high_freq)
    phase_diff: _Array1D = _instantaneous_phase(a_f) - _instantaneous_phase(b_f)
    plv: float = float(np.abs(np.mean(np.exp(1j * phase_diff))))
    return float(np.clip(plv, 0.0, 1.0))


def phase_locking_value_matrix(
    data: _Array2D,
    fs: float,
    low_freq: float = 0.5,
    high_freq: float = 45.0,
) -> np.ndarray:
    """Compute the full pairwise PLV matrix for all channel pairs.

    Args:
        data: Multichannel signal, shape ``(n_channels, n_times)``.
        fs: Sampling rate in Hertz.
        low_freq: Lower band edge (Hz).
        high_freq: Upper band edge (Hz).

    Returns:
        Symmetric ``(n_channels, n_channels)`` PLV matrix with unit diagonal.

    Raises:
        ValueError: If fewer than two channels are provided.
    """
    x: _Array2D = np.atleast_2d(np.asarray(data, dtype=np.float64))
    n_channels: int = x.shape[0]
    if n_channels < 2:
        raise ValueError("Need at least two channels for a PLV matrix.")
    matrix: np.ndarray = np.eye(n_channels, dtype=np.float64)
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            value: float = phase_locking_value(
                x[i], x[j], fs, low_freq, high_freq
            )
            matrix[i, j] = value
            matrix[j, i] = value
    return matrix
