"""Turn a picture of EEG traces into an approximate signal.

A picture holds neither volts nor seconds. Regular vertical grid lines are taken
as seconds (the usual EEG display); without them the width counts as ten seconds,
the usual page. Amplitudes are only relative. Results must be labelled as such.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

MAX_WIDTH: int = 2400
PAGE_S: float = 10.0
FS: float = 128.0


def _lines(share: np.ndarray, limit: float) -> np.ndarray:
    """Return the centres of narrow bands where ``share`` exceeds ``limit``."""
    lab, n = ndimage.label(share > limit)
    return np.array([np.mean(ix) for ix in (np.flatnonzero(lab == i + 1) for i in range(n))
                     if len(ix) <= max(4, len(share) // 150)])


def _regular_step(at: np.ndarray, size: int) -> float | None:
    """Spacing of a regular grid, or ``None``."""
    if len(at) < 4:
        return None
    gaps = np.diff(at)
    step = float(np.median(gaps))
    good = np.mean(np.abs(gaps - step) < 0.12 * step + 1) > 0.7
    return step if good and size / 60 < step < size / 3 else None


def _runs_of(column: np.ndarray) -> list[tuple[int, int]]:
    """Return ``(first, last)`` rows of every run of ink in one column."""
    edge = np.flatnonzero(np.diff(np.concatenate(([0], column.astype(np.int8), [0]))))
    return [(int(a), int(b) - 1) for a, b in zip(edge[::2], edge[1::2], strict=True)]


def _follow(
    runs: list[list[tuple[int, int]]], base: float, reach: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Trace one line column by column, starting from its resting height.

    Returns:
        The height per column and which columns really held ink of this line.
    """
    y = np.full(len(runs), np.nan)
    last: tuple[int, int] | None = None
    missed = 0
    for x, column in enumerate(runs):
        near = [r for r in column if last and r[0] <= last[1] + 3 and r[1] >= last[0] - 3]
        if not near:  # after a gap: whatever lies closest to where the line was, or rests
            missed += 1
            goal = base if last is None or missed > 8 else (last[0] + last[1]) / 2
            near = [r for r in column if abs((r[0] + r[1]) / 2 - base) < reach
                    and abs((r[0] + r[1]) / 2 - goal) < 0.5 * reach + 4]
            near = sorted(near, key=lambda r: abs((r[0] + r[1]) / 2 - goal))[:1]
        if not near:
            continue
        near.sort(key=lambda r: abs((r[0] + r[1]) / 2 - base))
        missed, last = 0, near[0]
        a, b = last
        thick = 4
        # A steep stroke fills the column; its far end is where the wave went.
        far = a if abs(a - base) > abs(b - base) else b
        y[x] = far if b - a > thick else (a + b) / 2
    seen = np.isfinite(y)
    cols = np.arange(len(y))
    filled = np.interp(cols, cols[seen], y[seen]) if seen.any() else np.full(len(y), base)
    return base - filled, seen


def read_traces(rgb: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Find EEG-like lines in an ``(h, w, 3)`` picture.

    Returns:
        ``(traces, fs)`` with traces in nominal microvolts, or ``None`` when the
        picture holds no such lines.
    """
    img = np.asarray(rgb, dtype=np.int16)
    h, w = img.shape[:2]
    if h < 40 or w < 200:
        return None
    paper = np.median(img.reshape(-1, 3)[:: max(1, h * w // 200_000)], axis=0)
    ink = np.abs(img - paper).max(axis=2) > 60
    if not 0.0005 < ink.mean() < 0.35:
        return None  # a photograph or an empty page
    faint = np.abs(img - paper).max(axis=2) > 18
    columns = _lines(faint.mean(axis=0), 0.6)
    rows = _lines(faint.mean(axis=1), 0.6)
    step = _regular_step(columns, w)
    grid_rows = _regular_step(rows, h) is not None and step is not None
    # Erase the grid, then close the holes it leaves in the traces.
    clean = ink.copy()
    gone = np.zeros(w, bool)
    if step:
        gone = ndimage.binary_dilation(faint.mean(axis=0) > 0.4, iterations=2)
        clean[:, gone] = False
    if grid_rows:
        shade = np.median(img[rows.astype(int)].reshape(-1, 3), axis=0)
        clean &= np.abs(img - shade).max(axis=2) > 40
    reach = max(7, w // 200)
    joined = ndimage.binary_dilation(clean, np.ones((2 * reach + 1, reach), bool))
    lab, _ = ndimage.label(joined, np.ones((3, 3)))
    wide = [box for box in ndimage.find_objects(lab)
            if box[1].stop - box[1].start > 0.3 * w
            and not (clean[box].mean() > 0.6 and box[0].stop - box[0].start > 4 * reach)]
    if not wide:
        return None
    left, right = min(b[1].start for b in wide), max(b[1].stop for b in wide)
    area = clean[:, left:right]
    width = right - left
    # Every line rests somewhere: resting heights stand out when rows are summed up.
    density = ndimage.gaussian_filter1d(area.sum(axis=1).astype(float), max(1.5, h / 220))
    rest, _ = find_peaks(density, distance=max(4, h // 60), prominence=0.015 * width)
    if not 0 < len(rest) <= 64:
        return None
    if len(rest) > 2:  # one line may rest at two heights: keep the clearer one
        apart = max(4, int(0.6 * np.median(np.diff(rest))))
        rest, _ = find_peaks(density, distance=apart, prominence=0.015 * width)
    gaps = np.diff(rest)
    usual = float(np.median(gaps)) if len(gaps) else h / 2
    # Bridge the narrow holes the erased grid leaves behind.
    bridged = ndimage.binary_closing(area, np.ones((1, 7), bool)) | area
    tall = 3 * usual  # longer strokes belong to a frame or a grid
    runs = [[r for r in _runs_of(bridged[:, x]) if r[1] - r[0] < tall] for x in range(width)]
    erased = gone[left:right]
    heaped = np.concatenate([np.zeros((1, width), int), np.cumsum(area, axis=0)])
    cols = np.arange(width)
    lines: list[np.ndarray] = []
    for k, base in enumerate(rest):
        reach_y = max(usual, *(0.9 * g for g in gaps[max(0, k - 1): k + 1]))
        line, seen = _follow(runs, float(base), reach_y)
        if seen.mean() < 0.75:
            continue
        place = base - line
        # A pen stroke is unbroken; a row of letters has a gap after every letter.
        top = np.clip(np.minimum(place, base).astype(int) - 5, 0, h)
        low = np.clip(np.maximum(place, base).astype(int) + 6, 0, h)
        inked = heaped[low, cols] > heaped[top, cols]
        if inked[~erased].mean() < 0.93:
            continue
        if any(np.mean(np.abs(place - other) < 2) > 0.5 for other in lines):
            continue  # the same line found twice
        lines.append(place)
    if not lines or all(np.std(t) < 0.6 for t in lines):
        return None  # ruled lines and frames are perfectly straight
    seconds = (right - left) / step if step else PAGE_S
    n = int(seconds * FS)
    if n < 2 * FS:
        return None
    at = np.linspace(left, right - 1, n)
    out = np.stack([np.interp(at, np.arange(left, right), np.median(t) - t) for t in lines])
    spread = float(np.median([s for s in out.std(axis=1) if s > 0.5] or [1.0]))
    return out * 20.0 / spread, FS
