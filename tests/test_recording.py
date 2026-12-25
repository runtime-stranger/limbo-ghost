"""Tests for the file reader, the whole-recording survey and the death verdict."""

from __future__ import annotations

import io

import mne
import numpy as np
import pytest
import scipy.io

from limbo_ghost.backend.report import analyse_recording
from limbo_ghost.data.recording import Recording, RecordingError, open_recording
from limbo_ghost.data.scenario_samples import make_sample

FS = 100


def edf_bytes(
    data: np.ndarray, fs: int = FS, bdf: bool = False, records: int | None = None
) -> bytes:
    """Write microvolt channels as a minimal EDF or BDF file."""
    n, seconds = data.shape[0], data.shape[1] // fs
    top = 8_388_607 if bdf else 32_767
    span = 3000.0

    def fields(values: list[object], width: int) -> bytes:
        return b"".join(str(v).encode().ljust(width)[:width] for v in values)

    head = (b"\xffBIOSEMI" if bdf else b"0".ljust(8)) + b" " * 160 + b"01.01.0100.00.00"
    count = seconds if records is None else records
    head += fields([256 * (n + 1)], 8) + b" " * 44 + fields([count, 1], 8) + fields([n], 4)
    head += fields([f"EEG C{i + 1}" for i in range(n)], 16) + b" " * 80 * n + fields(["uV"] * n, 8)
    head += fields([-span] * n, 8) + fields([span] * n, 8) + fields([-top] * n, 8)
    head += fields([top] * n, 8) + b" " * 80 * n + fields([fs] * n, 8) + b" " * 32 * n
    raw = np.round(data[:, : seconds * fs] / span * top).astype("<i4")
    body = raw.reshape(n, seconds, fs).transpose(1, 0, 2).reshape(-1)
    if bdf:
        return head + body.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    return head + body.astype("<i2").tobytes()


def opened(content: bytes, name: str, fs: float = 250.0) -> Recording:
    """Open bytes as an uploaded file."""
    return open_recording(io.BytesIO(content), name, fs)


def analysed(data: np.ndarray, fs: int = FS) -> dict:
    """Analyse channels through a real EDF file."""
    return analyse_recording(opened(edf_bytes(data, fs), "kayit.edf"), "kayit.edf")


class TestReader:
    """Every format gives back the values that were written."""

    @pytest.mark.parametrize("bdf", [False, True])
    def test_edf_matches_source_and_mne(self, bdf: bool, tmp_path) -> None:
        data = make_sample("normal", fs=FS, seed=3)
        name = "x.bdf" if bdf else "x.edf"
        path = tmp_path / name
        path.write_bytes(edf_bytes(data, bdf=bdf))
        with path.open("rb") as f:
            rec = open_recording(f, name)
            got = rec.read(0, rec.n_samples)
            part = rec.read(1234, 500)
        assert (rec.fs, rec.n_samples, rec.known_unit) == (FS, data.shape[1], True)
        np.testing.assert_allclose(got, data, atol=0.1)
        np.testing.assert_allclose(part, got[:, 1234:1734])
        load = mne.io.read_raw_bdf if bdf else mne.io.read_raw_edf
        reference = load(path, preload=True, verbose="ERROR").get_data() * 1e6
        np.testing.assert_allclose(got, reference, atol=1e-6)

    @pytest.mark.parametrize("records", [None, -1, 9999])
    def test_truncated_edf_reads_what_exists(self, records: int | None) -> None:
        content = edf_bytes(make_sample("normal", fs=FS), records=records)
        rec = opened(content[: -FS * 2 * 4 * 3 - 7], "x.edf")
        assert 30 * FS <= rec.n_samples <= 37 * FS
        assert np.isfinite(rec.read(0, rec.n_samples)).all()

    def test_csv_with_time_column_and_decimal_comma(self) -> None:
        data = make_sample("normal", fs=FS)[:2]
        rows = ["zaman;C3;C4"]
        for i, (a, b) in enumerate(data.T):
            rows.append(f"{i / FS:.2f};{a:.4f};{b:.4f}".replace(".", ","))
        rec = opened("\n".join(rows).encode(), "x.csv", 250)
        assert rec.fs == pytest.approx(FS, rel=0.01)
        assert len(rec.names) == 2
        np.testing.assert_allclose(rec.read(0, rec.n_samples), data, atol=1e-3)

    def test_csv_from_a_minimal_file_object(self) -> None:
        """Upload files on Python 3.10 have no ``readable`` method."""

        class Minimal:
            def __init__(self, content: bytes) -> None:
                self._f = io.BytesIO(content)
                self.read, self.seek, self.tell = self._f.read, self._f.seek, self._f.tell

        rec = open_recording(Minimal(b"1.5,2\n" * 1000), "x.csv", FS)
        assert (len(rec.names), rec.n_samples) == (2, 1000)

    def test_npy_and_mat(self) -> None:
        data = make_sample("normal", fs=FS)
        npy, mat = io.BytesIO(), io.BytesIO()
        np.save(npy, data.T)
        scipy.io.savemat(mat, {"eeg": data})
        for buf, name in ((npy, "x.npy"), (mat, "x.mat")):
            rec = opened(buf.getvalue(), name, FS)
            np.testing.assert_allclose(rec.read(0, rec.n_samples), data)

    @pytest.mark.parametrize("order", ["C", "F"])
    @pytest.mark.parametrize("tall", [True, False])
    def test_large_npy_is_read_in_blocks(
        self, monkeypatch: pytest.MonkeyPatch, order: str, tall: bool
    ) -> None:
        """Every memory layout gives the same samples as the in-memory reader."""
        data = np.vstack([np.arange(4000) / FS, make_sample("normal", fs=FS)[:3, :4000]])
        buf = io.BytesIO()
        np.save(buf, np.array(data.T if tall else data, order=order))
        small = opened(buf.getvalue(), "x.npy", 100.0)
        monkeypatch.setattr("limbo_ghost.data.recording.LAZY_NPY_BYTES", 0)
        big = opened(buf.getvalue(), "x.npy", 100.0)
        assert (big.names, big.n_samples) == (small.names, small.n_samples)
        assert big.fs == pytest.approx(small.fs)
        np.testing.assert_allclose(big.read(1234, 777), small.read(1234, 777))
        assert big.read(3900, 500).shape == small.read(3900, 500).shape
        with pytest.raises(RecordingError):
            opened(buf.getvalue()[:-4000], "x.npy")

    def test_memory_shortage_is_explained(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def full(*_: object) -> None:
            raise MemoryError

        monkeypatch.setattr("limbo_ghost.data.recording._from_array", full)
        with pytest.raises(RecordingError, match="EDF"):
            opened(b"1,2\n" * 5000, "x.csv")

    def test_pickled_npy_is_refused(self) -> None:
        """Object arrays could run code when loaded."""
        buf = io.BytesIO()
        np.save(buf, np.array([{"a": 1}], dtype=object), allow_pickle=True)
        with pytest.raises(RecordingError):
            opened(buf.getvalue(), "x.npy")

    @pytest.mark.parametrize(
        ("name", "content"),
        [("x.exe", b"MZ"), ("x.edf", b""), ("x.edf", b"0" * 300), ("x.bdf", b"\xff" * 4096),
         ("x.csv", b"a,b\nc,d"), ("x.txt", b"\x00" * 64), ("x.npy", b"junk"), ("x.mat", b"junk"),
         ("x.csv", b"1,2\n3,4")],
    )
    def test_broken_files_give_a_clear_error(self, name: str, content: bytes) -> None:
        with pytest.raises(RecordingError):
            opened(content, name)

    @pytest.mark.parametrize("fs", [0, -5, float("nan"), float("inf"), 1e9])
    def test_impossible_rates(self, fs: float) -> None:
        with pytest.raises(RecordingError):
            opened(b"1,2\n" * 5000, "x.csv", fs)


class TestVerdict:
    """Death is named only when activity fades and never returns."""

    def test_long_night_is_scanned_to_the_end(self) -> None:
        parts = [make_sample(k, fs=FS, seconds=600) for k in ("normal", "sleep", "dream")]
        body = analysed(np.hstack(parts))
        found = {x["key"] for x in body["scenario"]["found"]}
        assert {"normal", "sleep", "dream"} <= found
        assert body["window"]["total_s"] == 1800
        assert body["verdict"]["death"] == "no"

    def test_short_seizure_in_a_long_recording_is_found(self) -> None:
        calm = make_sample("normal", fs=FS, seconds=600)
        body = analysed(np.hstack([calm, make_sample("epilepsy", fs=FS, seconds=60), calm]))
        assert "epilepsy" in {x["key"] for x in body["scenario"]["found"]}
        assert body["verdict"]["death"] == "no"

    def test_fading_at_the_end_of_a_long_recording(self) -> None:
        calm = make_sample("normal", fs=FS, seconds=600)
        body = analysed(np.hstack([calm, make_sample("terminal", fs=FS, seconds=120)]))
        assert body["verdict"]["death"] == "yes"
        assert body["category"]["key"] == "terminal"

    def test_silence_that_ends_is_not_death(self) -> None:
        calm = make_sample("normal", fs=FS, seconds=120)
        quiet = 0.8 * np.random.default_rng(1).standard_normal((4, 60 * FS))
        body = analysed(np.hstack([calm, quiet, calm]))
        assert body["verdict"]["death"] == "no"

    def test_unplugged_cable_is_not_death(self) -> None:
        calm = make_sample("normal", fs=FS, seconds=120)
        body = analysed(np.hstack([calm, np.zeros((4, 60 * FS))]))
        assert body["verdict"]["death"] != "yes"

    def test_silence_from_start_to_end_is_unclear(self) -> None:
        quiet = 0.8 * np.random.default_rng(1).standard_normal((4, 120 * FS))
        assert analysed(quiet)["verdict"]["death"] == "unclear"

    def test_pure_zeros(self) -> None:
        assert analysed(np.zeros((2, 60 * FS)))["verdict"]["death"] == "unclear"

    def test_same_file_same_report(self) -> None:
        data = make_sample("dream", fs=FS)
        assert analysed(data) == analysed(data)
