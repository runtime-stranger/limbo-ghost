"""Frequency-domain filtering and artifact removal for EEG signals.

Implements:
    * bandpass_filter - FIR bandpass with zero-phase forward-backward pass.
    * notch_filter - Narrow-band IIR rejection of line noise (50/60 Hz).
    * wavelet_denoise - Soft-threshold wavelet denoising in Daubechies basis.

All filters operate on ``(n_channels, n_times)`` or ``(n_times,)`` arrays
and preserve the input shape, making them safe to drop into a streaming
pipeline.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.signal import savgol_filter

_Array2D = np.ndarray  # (n_channels, n_times)
_Array1D = np.ndarray  # (n_times,)
_InputArray = _Array1D | _Array2D


def bandpass_filter(
    data: _InputArray,
    fs: float,
    low_freq: float = 0.5,
    high_freq: float = 45.0,
    order: int = 4,
) -> _InputArray:
    """Apply a zero-phase Butterworth bandpass filter.

    Args:
        data: Input signal. Shape ``(n_channels, n_times)`` or ``(n_times,)``.
        fs: Sampling rate in Hertz.
        low_freq: Lower passband edge in Hertz (0.5 Hz default).
        high_freq: Upper passband edge in Hertz (45 Hz default).
        order: Filter order (4 default).

    Returns:
        Bandpassed signal with the same shape as ``data``.

    Raises:
        ValueError: If frequency edges are invalid relative to Nyquist.
    """
    nyquist: float = fs / 2.0
    if not (0.0 < low_freq < high_freq < nyquist):
        raise ValueError(
            f"Invalid band edges: need 0 < {low_freq} < {high_freq} < {nyquist}."
        )
    b, a = signal.butter(order, [low_freq, high_freq], btype="bandpass", fs=fs)
    x: _InputArray = np.atleast_2d(np.asarray(data, dtype=np.float64))
    y: _InputArray = signal.filtfilt(b, a, x, axis=-1)
    return y[0] if np.ndim(data) == 1 else y


def notch_filter(
    data: _InputArray,
    fs: float,
    freq: float = 50.0,
    quality_factor: float = 30.0,
) -> _InputArray:
    """Reject narrow-band line noise with an IIR notch filter.

    Args:
        data: Input signal. Shape ``(n_channels, n_times)`` or ``(n_times,)``.
        fs: Sampling rate in Hertz.
        freq: Center frequency to reject (50 or 60 Hz line noise).
        quality_factor: Q of the notch (30 default); higher is narrower.

    Returns:
        Notch-filtered signal with the same shape as ``data``.

    Raises:
        ValueError: If ``freq`` is not below the Nyquist frequency.
    """
    nyquist: float = fs / 2.0
    if not (0.0 < freq < nyquist):
        raise ValueError(f"Notch frequency {freq} Hz must be below Nyquist {nyquist} Hz.")
    b, a = signal.iirnotch(freq, quality_factor, fs=fs)
    x: _InputArray = np.atleast_2d(np.asarray(data, dtype=np.float64))
    y: _InputArray = signal.filtfilt(b, a, x, axis=-1)
    return y[0] if np.ndim(data) == 1 else y


def wavelet_denoise(
    data: _InputArray,
    fs: float,
    wavelet: str = "db4",
    level: int | None = None,
    mode: str = "soft",
) -> _InputArray:
    """Remove transient artifacts via wavelet soft-thresholding.

    Args:
        data: Input signal. Shape ``(n_channels, n_times)`` or ``(n_times,)``.
        fs: Sampling rate in Hertz (used to cap the decomposition level).
        wavelet: Wavelet family name (Daubechies-4 default).
        level: Decomposition level. Defaults to the largest level whose
            approximation still fits in the signal.
        mode: Threshold mode, ``"soft"`` or ``"hard"``.

    Returns:
        Denoised signal with the same shape as ``data``.
    """
    import pywt

    x: _InputArray = np.atleast_2d(np.asarray(data, dtype=np.float64))
    n_times: int = x.shape[-1]
    max_level: int = pywt.dwt_max_level(n_times, pywt.Wavelet(wavelet).dec_len)
    if level is None:
        level = min(max_level, int(np.log2(fs) + 1))
    level = max(1, min(level, max_level))

    out: _InputArray = np.empty_like(x)
    for i in range(x.shape[0]):
        coeffs = pywt.wavedec(x[i], wavelet=wavelet, level=level)
        sigma: float = np.median(np.abs(coeffs[-1])) / 0.6745
        threshold: float = sigma * np.sqrt(2.0 * np.log(n_times))
        denoised = [
            pywt.threshold(c, threshold, mode=mode)
            if idx > 0 and threshold > 0  # a constant line would divide by zero
            else c
            for idx, c in enumerate(coeffs)
        ]
        out[i] = pywt.waverec(denoised, wavelet=wavelet)[:n_times]
    return out[0] if np.ndim(data) == 1 else out


def baseline_wander_removal(
    data: _InputArray,
    fs: float,
    window_s: float = 0.5,
    polyorder: int = 3,
) -> _InputArray:
    """Remove slow baseline drift with a Savitzky-Golay smoother.

    The smoothed estimate is subtracted from the signal, leaving only the
    fast neural components intact.

    Args:
        data: Input signal. Shape ``(n_channels, n_times)`` or ``(n_times,)``.
        fs: Sampling rate in Hertz.
        window_s: Smoothing window length in seconds.
        polyorder: Polynomial order of the Savitzky-Golay filter.

    Returns:
        Baseline-corrected signal with the same shape as ``data``.
    """
    x: _InputArray = np.atleast_2d(np.asarray(data, dtype=np.float64))
    window: int = int(window_s * fs)
    if window % 2 == 0:
        window += 1
    window = max(5, min(window, x.shape[-1] - 1 if x.shape[-1] % 2 == 1 else x.shape[-1]))
    if window % 2 == 0:
        window -= 1
    baseline: _InputArray = savgol_filter(x, window_length=window, polyorder=polyorder, axis=-1)
    y: _InputArray = x - baseline
    return y[0] if np.ndim(data) == 1 else y
