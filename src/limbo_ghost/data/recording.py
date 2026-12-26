"""Readers for EEG files of any length (EDF, BDF, CSV, TXT, NPY, MAT).

EDF, BDF and large NPY files are read block by block, so a recording of several
gigabytes never has to fit in memory. Only numpy and scipy are used, which lets
the same code run on the server and inside the browser.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np

SUPPORTED: tuple[str, ...] = (".edf", ".bdf", ".csv", ".txt", ".npy", ".mat")
MAX_CHANNELS: int = 512
LAZY_NPY_BYTES: int = 64 * 1024**2  # larger NPY files stay on disk
_TOO_BIG = "Bu dosya belleğe sığmadı. Bu kadar büyük kayıtlar için EDF, BDF ya da NPY kullan."
_VOLTS: dict[str, float] = {"v": 1e6, "mv": 1e3, "uv": 1.0, "nv": 1e-3}


class RecordingError(ValueError):
    """The file cannot be read as an EEG recording (message is user-facing)."""


@dataclass
class Recording:
    """An opened recording; ``read`` returns ``(channels, samples)``."""

    names: list[str]
    fs: float
    n_samples: int
    read: Callable[[int, int], np.ndarray]
    known_unit: bool = False  # True when values are certainly microvolts
    notes: list[str] = field(default_factory=list)
    unit: str = ""  # set when the reader already knows it ("normalized": no true voltage)
    source: str = "signal"  # "picture" when the values were traced from an image

    @property
    def duration_s(self) -> float:
        """Length of the recording in seconds."""
        return self.n_samples / self.fs


def _text(raw: bytes) -> str:
    return raw.decode("latin-1").strip(" \x00")


def _open_edf(f: BinaryIO, bdf: bool) -> Recording:
    """Open an EDF/EDF+ or BDF file; keeps the channels sharing the main rate."""
    try:
        head = f.read(256)
        if len(head) < 256:
            raise ValueError("header")
        n_records, record_s = int(_text(head[236:244])), float(_text(head[244:252]))
        ns = int(_text(head[252:256]))
        if not 0 < ns <= MAX_CHANNELS or record_s < 0:
            raise ValueError("header")
        block = f.read(256 * ns)
        if len(block) < 256 * ns:
            raise ValueError("header")
        pos, cols = 0, []
        for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
            cols.append([_text(block[pos + i * width: pos + (i + 1) * width]) for i in range(ns)])
            pos += width * ns
        labels, dims = cols[0], cols[2]
        pmin, pmax, dmin, dmax = (np.array([float(v) for v in cols[k]]) for k in (3, 4, 5, 6))
        spr = np.array([int(v) for v in cols[8]])
        if np.any(spr < 0) or np.any(spr > 10_000_000):
            raise ValueError("samples")
    except ValueError as exc:
        raise RecordingError("EDF/BDF başlığı okunamadı; dosya bozuk veya eksik olabilir.") from exc

    width = 3 if bdf else 2
    offset, rec_bytes = 256 * (ns + 1), int(spr.sum()) * width
    size = f.seek(0, io.SEEK_END)
    if rec_bytes == 0:
        raise RecordingError("EDF/BDF dosyasında sinyal yok.")
    available = (size - offset) // rec_bytes
    notes = []
    if n_records != -1 and available < n_records:
        notes.append("truncated")
    n_records = available if n_records < 0 else min(n_records, available)
    if n_records < 1 or record_s <= 0:
        raise RecordingError("EDF/BDF dosyasında okunabilir sinyal kaydı yok.")

    scale = np.array([_VOLTS.get(re.sub("[µμ]", "u", d.lower()), 0.0) for d in dims])
    usable = [i for i in range(ns) if "annot" not in labels[i].lower() and spr[i] > 1
              and dmax[i] != dmin[i] and pmax[i] != pmin[i]]
    # Channels without a voltage unit (temperature, saturation) are not EEG.
    volts = [i for i in usable if scale[i] > 0]
    keep = volts or usable
    if not keep:
        raise RecordingError("EDF/BDF dosyasında EEG kanalı bulunamadı.")
    eeg = [i for i in keep if "eeg" in labels[i].lower()] or keep
    rate = max({int(spr[i]) for i in eeg}, key=lambda s: sum(spr[i] == s for i in eeg))
    keep = [i for i in keep if spr[i] == rate]
    gain = (pmax - pmin) / (dmax - dmin)
    starts = np.concatenate(([0], np.cumsum(spr)[:-1]))

    def read(first: int, count: int) -> np.ndarray:
        a = max(0, first // rate)
        b = min(n_records, -(-(first + count) // rate))
        f.seek(offset + a * rec_bytes)
        raw = np.frombuffer(f.read((b - a) * rec_bytes), dtype=np.uint8)
        raw = raw[: raw.size // rec_bytes * rec_bytes].reshape(-1, rec_bytes)
        out = np.empty((len(keep), raw.shape[0] * rate))
        for row, i in enumerate(keep):
            part = raw[:, starts[i] * width: (starts[i] + rate) * width]
            if bdf:
                p = part.reshape(-1, 3).astype(np.int32)
                val = p[:, 0] | (p[:, 1] << 8) | (p[:, 2] << 16)
                val = np.where(val >= 1 << 23, val - (1 << 24), val)
            else:
                val = np.frombuffer(part.tobytes(), dtype="<i2")
            out[row] = ((val - dmin[i]) * gain[i] + pmin[i]) * (scale[i] or 1.0)
        return out[:, first - a * rate: first - a * rate + count]

    return Recording([labels[i] for i in keep], rate / record_s, int(n_records) * rate, read,
                     known_unit=bool(volts), notes=notes)


def _from_array(
    arr: np.ndarray, fs: float, names: list[str] | None = None, notes: list[str] | None = None,
) -> Recording:
    """Wrap an in-memory table, dropping a time column if there is one."""
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.number) or np.iscomplexobj(arr):
        raise RecordingError("Dosya kanal x örnek biçiminde sayısal bir tablo içermeli.")
    if arr.shape[0] > arr.shape[1]:
        arr = arr.T
    if arr.shape[0] > MAX_CHANNELS:
        raise RecordingError("Dosyadaki kanal sayısı EEG için çok yüksek.")
    arr = arr.astype(np.float64)
    notes = list(notes or [])
    names = names if names and len(names) == len(arr) else [f"CH{i + 1}" for i in range(len(arr))]
    # A steadily rising first column is a clock or a sample counter.
    step = np.diff(arr[0])
    mid = float(np.median(step)) if step.size else 0.0
    if len(arr) > 1 and mid > 0 and float(np.mean(np.abs(step - mid) < 0.1 * mid)) > 0.98:
        named = bool(re.search("time|zaman|sec|san|^t$|stamp", names[0].lower()))
        if mid < 0.1 or named:
            rate = 1.0 / mid if mid < 0.1 else 1000.0 / mid
            if 20 <= rate <= 20_000:
                fs = rate
                notes.append("clock")
        arr, names = arr[1:], names[1:]
    if not np.isfinite(arr).any():
        raise RecordingError("Dosyada okunabilir sayısal EEG verisi yok.")
    return Recording(names, fs, arr.shape[1], lambda a, n: arr[:, a: a + n], notes=notes)


def _open_npy(f: BinaryIO, fs: float) -> Recording:
    """Read an NPY table; large ones are left on disk and read in blocks."""
    fmt = np.lib.format
    size = f.seek(0, io.SEEK_END)
    f.seek(0)
    if size <= LAZY_NPY_BYTES:
        arr = np.load(f, allow_pickle=False)
        if not isinstance(arr, np.ndarray):
            raise RecordingError("NPY dosyası tek bir tablo içermeli.")
        return _from_array(arr, fs)
    major, _ = fmt.read_magic(f)
    header = fmt.read_array_header_1_0 if major == 1 else fmt.read_array_header_2_0
    shape, fortran, dtype = header(f)
    start, item = f.tell(), dtype.itemsize
    if dtype.kind not in "iuf" or not 1 <= len(shape) <= 2:
        raise RecordingError("Dosya kanal x örnek biçiminde sayısal bir tablo içermeli.")
    if size - start < item * int(np.prod(shape, dtype=np.int64)):
        raise ValueError("truncated")
    tall = len(shape) == 2 and shape[0] > shape[1]
    channels, total = (1, shape[0]) if len(shape) == 1 else (min(shape), max(shape))
    if channels > MAX_CHANNELS:
        raise RecordingError("Dosyadaki kanal sayısı EEG için çok yüksek.")
    together = channels == 1 or tall != fortran  # samples of one moment lie side by side

    def raw(first: int, count: int) -> np.ndarray:
        count = max(0, min(count, total - first))
        if together:
            f.seek(start + first * channels * item)
            block = np.frombuffer(f.read(count * channels * item), dtype=dtype)
            return block.reshape(-1, channels).T.astype(np.float64)
        out = np.empty((channels, count))
        for c in range(channels):
            f.seek(start + (c * total + first) * item)
            out[c] = np.frombuffer(f.read(count * item), dtype=dtype)
        return out

    # A stretch from the middle tells whether the first column is a clock.
    probe = _from_array(raw(total // 2, 20_000), fs)
    drop = channels - len(probe.names)
    return Recording(probe.names, probe.fs, total, lambda a, n: raw(a, n)[drop:], notes=probe.notes)


def _number(value: str, decimal_comma: bool) -> float:
    value = value.strip().strip('"')
    if value.lower() in {"", "nan", "na", "null"}:
        return float("nan")
    return float(value.replace(",", ".") if decimal_comma else value)


class _Raw(io.RawIOBase):
    """Give any seekable file the full raw interface.

    Before Python 3.11 the temporary file behind an upload lacks ``readable``.
    """

    def __init__(self, f: BinaryIO) -> None:
        self._f = f

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        self._f.seek(offset, whence)
        return self._f.tell()

    def readinto(self, buffer: memoryview) -> int:
        data = self._f.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def _open_table(f: BinaryIO, fs: float) -> Recording:
    """Read CSV/TXT with any common delimiter, header and decimal comma."""
    text = io.TextIOWrapper(
        io.BufferedReader(_Raw(f)), encoding="utf-8-sig", errors="replace", newline=""
    )
    try:
        head = [ln for ln in (text.readline() for _ in range(60)) if ln.strip()]
        if not head:
            raise RecordingError("Dosya boş.")
        body = head[-1]
        delim = next((d for d in (";", "\t", ",") if d in body), None)
        comma = delim != "," and "," in body

        def cells(line: str) -> list[str]:
            return line.rstrip("\r\n").rstrip(delim or " ").split(delim)

        def numeric(line: str) -> list[float] | None:
            try:
                return [_number(c, comma) for c in cells(line)]
            except ValueError:
                return None

        first = next((i for i, ln in enumerate(head) if numeric(ln)), None)
        if first is None:
            raise RecordingError("CSV/TXT içinde sayısal EEG verisi bulunamadı.")
        width = len(numeric(head[-1]) or numeric(head[first]) or [])
        names = None
        if first:
            names = [c.strip() for c in next(csv.reader([head[first - 1]], delimiter=delim or " "))]
        text.seek(0)
        rows: list[list[float]] = []
        chunks: list[np.ndarray] = []
        bad = 0
        for line in text:
            if not line.strip():
                continue
            values = numeric(line)
            if values is None or len(values) != width:
                bad += 1
                continue
            rows.append(values)
            if len(rows) == 50_000:
                chunks.append(np.array(rows, dtype=np.float32 if width > 8 else np.float64))
                rows = []
        if rows:
            chunks.append(np.array(rows, dtype=np.float64))
    finally:
        text.detach()
    total = sum(len(c) for c in chunks)
    if not total:
        raise RecordingError("CSV/TXT içinde sayısal EEG verisi bulunamadı.")
    skipped = max(0, bad - first)
    if skipped > 0.05 * total:
        raise RecordingError("CSV/TXT satırlarının çoğu düzensiz; tablo okunamadı.")
    return _from_array(np.concatenate(chunks), fs, names, ["skipped"] if skipped else [])


def _open_mat(f: BinaryIO, fs: float) -> Recording:
    """Read the largest numeric matrix of a MATLAB file."""
    from scipy.io import loadmat

    try:
        mat = loadmat(f)
    except MemoryError:
        raise
    except NotImplementedError as exc:
        raise RecordingError("MATLAB 7.3 dosyası okunamıyor; '-v7' olarak yeniden kaydet.") from exc
    except Exception as exc:
        raise RecordingError("MAT dosyası okunamadı; bozuk olabilir.") from exc
    fields = {k: np.asarray(v) for k, v in mat.items() if not k.startswith("__")}
    for name in ("fs", "Fs", "FS", "srate", "sfreq", "sampling_rate"):
        if name in fields and fields[name].size == 1:
            value = float(np.ravel(fields[name])[0])
            fs = value if 20 <= value <= 20_000 else fs
    tables = [v for v in fields.values()
              if v.ndim == 2 and np.issubdtype(v.dtype, np.number) and v.size > 32]
    if not tables:
        raise RecordingError("MAT içinde uygun bir EEG tablosu bulunamadı.")
    return _from_array(max(tables, key=lambda v: v.size), fs)


def open_recording(f: BinaryIO, filename: str, fs_hint: float = 250.0) -> Recording:
    """Open an uploaded file.

    Args:
        f: Seekable binary file, kept open while the recording is in use.
        filename: Original name; only its extension is used.
        fs_hint: Sampling rate for formats that do not store one.

    Raises:
        RecordingError: With a readable message when the file is not usable.
    """
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUPPORTED:
        raise RecordingError(
            f"Desteklenmeyen dosya türü: {suffix or '?'}. EDF, BDF, CSV, TXT, NPY veya MAT yükle."
        )
    if f.seek(0, io.SEEK_END) == 0:
        raise RecordingError("Dosya boş.")
    f.seek(0)
    if not (np.isfinite(fs_hint) and 20 <= fs_hint <= 20_000):
        raise RecordingError("Saniyedeki ölçüm sayısı 20 ile 20.000 arasında olmalı.")
    try:
        if suffix in {".edf", ".bdf"}:
            rec = _open_edf(f, bdf=suffix == ".bdf")
        elif suffix in {".csv", ".txt"}:
            rec = _open_table(f, float(fs_hint))
        elif suffix == ".mat":
            rec = _open_mat(f, float(fs_hint))
        else:
            try:
                rec = _open_npy(f, float(fs_hint))
            except (RecordingError, MemoryError):
                raise
            except Exception as exc:
                raise RecordingError("NPY dosyası okunamadı; bozuk olabilir.") from exc
    except MemoryError as exc:
        raise RecordingError(_TOO_BIG) from exc
    if rec.duration_s < 2:
        raise RecordingError("Yetersiz EEG verisi (en az 2 saniye gerekli).")
    return rec
