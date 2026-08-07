"""Algorithmic-complexity metrics for binarized neural signals.

``lempel_ziv_complexity`` measures the number of distinct patterns required
to reproduce a binary sequence — a proxy for information density. During
terminal EEG, complexity typically drops sharply as the signal flattens,
then briefly resurges during the terminal electrical discharge. This
metric quantifies exactly that collapse/resurge pattern.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

_Array1D = np.ndarray  # (n_times,)


def _lempel_ziv_raw(sequence: Sequence[int]) -> int:
    """Return the raw Lempel-Ziv complexity count for a binary sequence.

    Implements the classic LZ76 incremental parsing algorithm.

    Args:
        sequence: Binary sequence of ``0``/``1`` values.

    Returns:
        Number of distinct patterns in the LZ76 parsing of ``sequence``.
    """
    symbols = [int(s) for s in sequence]
    n: int = len(symbols)
    if n == 0:
        return 0
    c: int = 1
    start: int = 1
    i: int = 0
    k: int = 1
    k_max: int = 1
    while True:
        if symbols[i + k - 1] == symbols[start + k - 1]:
            k += 1
            if start + k > n:
                c += 1
                break
        else:
            k_max = max(k_max, k)
            i += 1
            if i == start:
                c += 1
                start += k_max
                if start + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    return c


def _binarize(
    data: _Array1D,
    threshold: float | str = "median",
) -> list[int]:
    """Convert a real-valued signal into a binary ``0/1`` sequence.

    Args:
        data: Real-valued signal.
        threshold: ``"median"`` uses the median as the split point;
            otherwise a fixed numeric threshold is used.

    Returns:
        Binary list aligned with ``data``.
    """
    x: _Array1D = np.asarray(data, dtype=np.float64).ravel()
    if threshold == "median":
        thr: float = float(np.median(x))
    else:
        thr = float(threshold)
    return [1 if v > thr else 0 for v in x]


def lempel_ziv_complexity(
    data: _Array1D,
    normalize: bool = True,
    threshold: float | str = "median",
) -> float:
    """Compute the (optionally normalized) Lempel-Ziv complexity of a signal.

    Args:
        data: Single-channel signal, shape ``(n_times,)``.
        normalize: If True, divide by the theoretical maximum complexity
            ``n / log2(n)`` so results land in ``(0, 1]``.
        threshold: Binarization threshold; ``"median"`` or a float.

    Returns:
        LZC value. Unnormalized values grow with signal length; normalized
        values are length-invariant and range in ``(0, 1]``.

    Raises:
        ValueError: If ``data`` is empty.
    """
    x: _Array1D = np.asarray(data, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("lempel_ziv_complexity requires a non-empty signal.")
    binary: list[int] = _binarize(x, threshold=threshold)
    raw: int = _lempel_ziv_raw(binary)
    if not normalize or x.size <= 1:
        return float(raw)
    n: int = x.size
    max_c: float = n / (np.log2(n) if n > 1 else 1.0)
    return float(np.clip(raw / max_c, 0.0, 1.0))
