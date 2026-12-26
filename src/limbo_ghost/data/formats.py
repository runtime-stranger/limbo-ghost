"""Open one upload: a single file, or several files that form one recording.

EDF, BDF, CSV, TXT, NPY and MAT use the project's own readers. GDF, BrainVision,
EEGLAB, FIF, CNT, EGI and Nihon Kohden go through MNE-Python, which reads blocks
from disk. PDF, pictures and PowerPoint files are read as documents.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import tempfile
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from limbo_ghost.data.documents import DOCUMENTS, open_document
from limbo_ghost.data.recording import (
    _TOO_BIG,
    MAX_CHANNELS,
    SUPPORTED,
    Recording,
    RecordingError,
    open_recording,
)

MAX_TOTAL_BYTES: int = 10 * 1024**3
_VIA_MNE: tuple[str, ...] = (
    ".vhdr", ".ahdr", ".set", ".gdf", ".fif", ".cnt", ".raw", ".eeg", ".mff",
)
_MISSING = {
    ".vmrk": "VMRK tek başına açılmaz; aynı kaydın VHDR ve EEG dosyalarını da ekle.",
    ".amrk": "AMRK tek başına açılmaz; aynı kaydın AHDR ve EEG dosyalarını da ekle.",
    ".fdt": "FDT tek başına açılmaz; aynı adlı SET dosyasını da ekle.",
}


@dataclass
class Opened:
    """What an upload turned out to be."""

    name: str
    recording: Recording | None
    document: dict[str, Any] | None = None


def _suffix(name: str) -> str:
    low = name.lower()
    return ".fif" if low.endswith(".fif.gz") else Path(low).suffix


def _main_file(names: list[str]) -> str:
    """Pick the file that describes the recording."""
    for name in names:
        for part in Path(name).parts:
            if part.lower().endswith(".mff"):
                return name[: name.index(part) + len(part)]
    order = (*_VIA_MNE, *SUPPORTED, *DOCUMENTS)
    known = [n for n in names if _suffix(n) in order]
    if known:
        return min(known, key=lambda n: order.index(_suffix(n)))
    for name in names:
        if _suffix(name) in _MISSING:
            raise RecordingError(_MISSING[_suffix(name)])
    raise RecordingError(f"Desteklenmeyen dosya türü: {_suffix(names[0]) or '?'}.")


@contextlib.contextmanager
def _nihon(path: Path) -> Iterator[Path]:
    """Present a Nihon Kohden set with the capital extensions MNE looks for."""
    mates = [p for p in path.parent.iterdir() if p.stem.lower() == path.stem.lower()]
    if all(p.suffix == p.suffix.upper() and p.stem == path.stem for p in mates):
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="limbo_nk_") as tmp:
        for other in path.parent.iterdir():
            if other.is_file() and other.stem.lower() == path.stem.lower():
                target = Path(tmp) / (path.stem + other.suffix.upper())
                for link in (os.symlink, os.link, shutil.copyfile):
                    try:
                        link(other.resolve(), target)
                        break
                    except OSError:
                        continue
        yield Path(tmp) / (path.stem + ".EEG")


def _read_cnt(mne: Any, path: Path) -> Any:
    with path.open("rb") as f:
        magic = f.read(4)
    if magic in {b"RIFF", b"RF64"}:
        raise RecordingError(
            "Bu CNT, ANT Neuro (eego) biçiminde; burada açılamıyor. EDF olarak dışa aktar."
        )
    try:
        return mne.io.read_raw_cnt(path, preload=False)
    except RuntimeError:  # an incomplete header hides the sample size
        best, rough = None, np.inf
        for kind in ("int16", "int32"):
            try:
                raw = mne.io.read_raw_cnt(path, preload=False, data_format=kind)
                x = raw[:, : min(raw.n_times, 4000)][0]
            except (RuntimeError, ValueError, OSError):
                continue
            # The wrong size turns a smooth signal into jumps between samples.
            jump = float(np.median(np.std(np.diff(x), axis=1) / (np.std(x, axis=1) + 1e-30)))
            if jump < rough:
                best, rough = raw, jump
        if best is None:
            raise
        return best


def _open_raw(mne: Any, path: Path) -> Any:
    suffix = _suffix(path.name)
    if suffix in {".vhdr", ".ahdr"}:
        return mne.io.read_raw_brainvision(path, preload=False)
    if suffix == ".set":
        try:
            return mne.io.read_raw_eeglab(path, preload=False)
        except TypeError:  # cut into epochs
            return mne.io.read_epochs_eeglab(path)
    if suffix == ".gdf":
        return mne.io.read_raw_gdf(path, preload=False)
    if suffix == ".fif":
        try:
            return mne.io.read_raw_fif(path, preload=False, allow_maxshield="yes")
        except ValueError:
            return mne.read_epochs(path, preload=True)
    if suffix == ".cnt":
        return _read_cnt(mne, path)
    return mne.io.read_raw_egi(path, preload=False)


def _from_mne(raw: Any, mne: Any) -> Recording:
    """Wrap an MNE object; blocks stay on disk until they are read."""
    kinds = raw.get_channel_types()
    for wanted in ("eeg", "seeg", "ecog", "dbs"):
        picks = [i for i, k in enumerate(kinds) if k == wanted]
        if picks:
            break
    else:
        raise RecordingError("Dosyada EEG kanalı bulunamadı.")
    picks = picks[:MAX_CHANNELS]
    names = [raw.ch_names[i] for i in picks]
    fs = float(raw.info["sfreq"])
    notes: list[str] = []
    if isinstance(raw, mne.BaseEpochs):
        x = np.concatenate(list(raw.get_data(copy=False)[:, picks]), axis=1) * 1e6
        total, notes = x.shape[1], ["epochs"]

        def read(first: int, count: int) -> np.ndarray:
            return x[:, first: first + count]
    else:
        total = int(raw.n_times)

        def read(first: int, count: int) -> np.ndarray:
            last = min(total, first + count)
            return np.asarray(raw[picks, first:last][0]) * 1e6

    rec = Recording(names, fs, total, read, known_unit=True, notes=notes)
    # Some files carry a wrong or missing voltage scale: keep the shape, drop the volts.
    n = min(total, int(10 * fs))
    probe = np.nan_to_num(read((total - n) // 2, n))
    spread = np.std(probe, axis=1)
    level = float(np.median(spread[spread > 0])) if np.any(spread > 0) else 0.0
    if level > 5000:
        rec.read = lambda a, c: read(a, c) * (20.0 / level)
        rec.unit = "normalized"
    return rec


@contextlib.contextmanager
def open_upload(root: Path, names: list[str], fs_hint: float = 250.0) -> Iterator[Opened]:
    """Open the files ``names`` (relative to ``root``) as one recording or document.

    Raises:
        RecordingError: With a readable message when the upload is not usable.
    """
    if not names:
        raise RecordingError("Dosya yok.")
    main = _main_file(names)
    path, suffix, shown = root / main, _suffix(main), Path(main).name
    if suffix in SUPPORTED:
        with path.open("rb") as f:
            yield Opened(shown, open_recording(f, shown, fs_hint))
        return
    if suffix in DOCUMENTS:
        with path.open("rb") as f:
            info, rec = open_document(f, shown)
        yield Opened(shown, rec, info)
        return
    with contextlib.ExitStack() as stack:
        try:
            import mne

            mne.set_log_level("ERROR")
            stack.enter_context(warnings.catch_warnings())
            warnings.simplefilter("ignore")
            if suffix == ".eeg":
                with path.open("rb") as f:
                    known = re.match(rb"(EEG|DAE)-\d{4}|QI-403A", f.read(16)) or any(
                        _suffix(n) in {".21e", ".pnt"} for n in names)
                if not known:
                    raise RecordingError(
                        "Bu EEG dosyası tek başına açılmaz. BrainVision ise VHDR ve VMRK, "
                        "Nihon Kohden ise 21E ve PNT dosyalarını da ekle."
                    )
                raw = mne.io.read_raw_nihon(stack.enter_context(_nihon(path)), preload=False)
            else:
                raw = _open_raw(mne, path)
            if hasattr(raw, "close"):
                stack.callback(raw.close)
            rec = _from_mne(raw, mne)
        except RecordingError:
            raise
        except MemoryError as exc:
            if path.is_file() and path.stat().st_size < 100 * 1024**2:  # a nonsense header
                raise RecordingError(f"{suffix[1:].upper()} dosyası okunamadı; bozuk.") from exc
            raise RecordingError(_TOO_BIG) from exc
        except FileNotFoundError as exc:
            lost = Path(str(exc.filename or "")).name
            raise RecordingError(
                "Kaydın eşlik eden dosyası eksik" + (f": {lost}" if lost else "")
                + ". Aynı kaydın bütün dosyalarını birlikte ekle."
            ) from exc
        except Exception as exc:
            raise RecordingError(
                f"{suffix[1:].upper()} dosyası okunamadı; bozuk, eksik ya da alışılmadık olabilir."
            ) from exc
        if rec.duration_s < 2:
            raise RecordingError("Yetersiz EEG verisi (en az 2 saniye gerekli).")
        yield Opened(shown, rec)
