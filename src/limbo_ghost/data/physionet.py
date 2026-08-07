"""PhysioNet clinical EEG loading and sampling.

Provides robust offline loaders for the open-access PhysioNet cardiac
arrest / anoxia EEG datasets plus a fully automated download pipeline.
All subject metadata is either dropped or routed through the
de-identification layer before any downstream use.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from limbo_ghost.utils.logger import log_event

logger = logging.getLogger(__name__)

# Canonical open-access PhysioNet database identifiers.
KNOWN_DATABASES: dict[str, str] = {
    "nbed": "PhysioNet - Neurobiology of EEG in Emergency",
    "capno": "PhysioNet - Capnobase (respiratory, non-EEG)",
}

_Array1D = np.ndarray
_Array2D = np.ndarray


@dataclass
class PhysioNetDataset:
    """Pointer + cached reader for a PhysioNet database directory."""

    local_dir: str | Path
    database: str = "nbed"
    sample_rate: float = 250.0
    channel_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate and normalize the directory path."""
        self.local_dir = Path(self.local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)

    def list_files(self, ext: str = "*.edf") -> list[Path]:
        """List dataset files of a given extension.

        Args:
            ext: Glob extension pattern (default ``*.edf``).

        Returns:
            Sorted list of matching file paths.
        """
        files: list[Path] = sorted(self.local_dir.glob(ext))
        log_event("data.scanned", channel=str(self.local_dir), count=len(files))
        return files


def _ensure_mne() -> None:
    """Import and return ``mne`` with a clear error message.

    Raises:
        RuntimeError: If ``mne`` is not installed.
    """
    try:
        import mne  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "mne is required for PhysioNet EDF loading. "
            "Install with: pip install mne"
        ) from exc


def load_edf_segment(
    path: str | Path,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    pick_channels: list[str] | None = None,
    preload: bool = True,
) -> tuple[_Array2D, float, list[str]]:
    """Load an EDF/BDF segment as a raw ``(channels, samples)`` array.

    Args:
        path: Path to the ``.edf`` / ``.bdf`` file.
        start_sec: Start offset in seconds.
        duration_sec: Length to read in seconds; ``None`` reads the whole
            recording.
        pick_channels: Subset of channel names to keep; ``None`` keeps all.
        preload: Read samples into memory immediately.

    Returns:
        ``(data, fs, channel_names)`` where ``data`` has shape
        ``(n_channels, n_samples)``.

    Raises:
        RuntimeError: If ``mne`` is unavailable or the file cannot be read.
    """
    _ensure_mne()
    import mne

    try:
        raw = mne.io.read_raw_edf(str(path), preload=preload, verbose="ERROR")
    except Exception as exc:
        raise RuntimeError(f"Failed to read EDF {path}: {exc}") from exc

    fs: float = float(raw.info["sfreq"])
    if pick_channels:
        raw.pick_channels(pick_channels)
    channel_names: list[str] = list(raw.ch_names)

    end_sec: float
    if duration_sec is None:
        end_sec = raw.times[-1]
    else:
        end_sec = min(raw.times[-1], start_sec + duration_sec)
    if end_sec <= start_sec:
        raise ValueError(
            f"Invalid segment bounds [{start_sec}, {end_sec}] for {path}."
        )

    data, _ = raw[:, int(start_sec * fs) : int(end_sec * fs)]
    log_event("data.loaded", channel=str(path), samples=int(data.shape[1]))
    return data, fs, channel_names


def load_mat_segment(
    path: str | Path,
    field: str = "data",
) -> tuple[_Array2D, float, list[str]]:
    """Load a MATLAB ``.mat`` EEG segment (channels x samples layout).

    Args:
        path: Path to the ``.mat`` file.
        field: Variable name containing the EEG matrix.

    Returns:
        ``(data, fs, channel_names)``. ``fs`` and channel names default to
        ``250.0`` and ``["CH0", ...]`` when not embedded in the file.

    Raises:
        RuntimeError: If ``scipy.io.loadmat`` cannot parse the file.
    """
    from scipy.io import loadmat

    try:
        contents = loadmat(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read MAT {path}: {exc}") from exc

    if field not in contents:
        raise ValueError(
            f"Field '{field}' not found in {path}. Available: {list(contents)[:10]}"
        )
    data: _Array2D = np.asarray(contents[field], dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"Expected a 2D channel x sample matrix, got {data.ndim}D.")

    fs: float = 250.0
    if "fs" in contents:
        fs = float(np.ravel(np.asarray(contents["fs"]))[0])

    channel_names: list[str] = [f"CH{i}" for i in range(data.shape[0])]
    log_event("data.loaded", channel=str(path), samples=int(data.shape[1]))
    return data, fs, channel_names


def download_physionet_dataset(
    database: str,
    local_dir: str | Path,
    records: list[str] | None = None,
) -> list[Path]:
    """Automatically download a PhysioNet database subset via ``wfdb``.

    Args:
        database: PhysioNet database name (e.g. ``"nbed"``).
        local_dir: Local directory to store the downloaded files.
        records: Subset of record names to fetch; ``None`` fetches the
            database manifest.

    Returns:
        List of downloaded record paths.

    Raises:
        RuntimeError: If ``wfdb`` is unavailable or the download fails.
    """
    try:
        import wfdb
    except ImportError as exc:
        raise RuntimeError(
            "wfdb is required for PhysioNet downloads. "
            "Install with: pip install wfdb"
        ) from exc

    dest: Path = Path(local_dir)
    dest.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    try:
        if records is None:
            manifest = wfdb.io.get_record_list(database, channels=True)
            records = [rec for rec, *_ in manifest]
        for record in records:
            wfdb.rdsamp(record, pn_dir=database, write_to=str(dest), sampfrom=0)
            wfdb.rdann(record, pn_dir=database, write_to=str(dest))
            paths.append(dest / f"{record}.dat")
    except Exception as exc:
        raise RuntimeError(f"PhysioNet download failed: {exc}") from exc

    log_event("data.downloaded", channel=str(dest), count=len(paths))
    return paths
