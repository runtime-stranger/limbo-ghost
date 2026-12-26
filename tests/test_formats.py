"""Tests for the wider file support: EEG formats, documents, pictures, chunked uploads."""

from __future__ import annotations

import io
import struct
import zipfile
from pathlib import Path

import mne
import numpy as np
import pytest
import scipy.io
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from limbo_ghost.backend.app import create_app
from limbo_ghost.backend.intake import analyse_files
from limbo_ghost.backend.uploads import UploadError, UploadStore, safe_name
from limbo_ghost.data.documents import open_document
from limbo_ghost.data.formats import MAX_TOTAL_BYTES, open_upload
from limbo_ghost.data.pictures import read_traces
from limbo_ghost.data.recording import RecordingError
from limbo_ghost.data.scenario_samples import make_sample
from limbo_ghost.utils.config import Settings

FS = 100.0
DATA = make_sample("normal", fs=FS, seed=4)[:3, :4000]
NAMES = ["C3", "C4", "O1"]


def write_brainvision(root: Path) -> list[str]:
    channels = "\n".join(f"Ch{i + 1}={n},,0.1,µV" for i, n in enumerate(NAMES))
    (root / "a.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\n"
        "DataFile=a.eeg\nMarkerFile=a.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
        f"NumberOfChannels=3\nSamplingInterval={1e6 / FS:g}\n\n[Binary Infos]\n"
        f"BinaryFormat=INT_16\n\n[Channel Infos]\n{channels}\n", encoding="utf-8")
    (root / "a.vmrk").write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\n"
        "DataFile=a.eeg\n\n[Marker Infos]\nMk1=New Segment,,1,1,0,20200101000000000000\n",
        encoding="utf-8")
    (root / "a.eeg").write_bytes(np.round(DATA.T * 10).astype("<i2").tobytes())
    return ["a.eeg", "a.vhdr", "a.vmrk"]


def write_eeglab(root: Path) -> list[str]:
    DATA.astype("<f4").T.tofile(root / "a.fdt")
    chan = np.array([(n,) for n in NAMES], dtype=[("labels", object)])
    scipy.io.savemat(root / "a.set", {"EEG": {
        "nbchan": 3.0, "trials": 1.0, "pnts": float(DATA.shape[1]), "srate": FS, "xmin": 0.0,
        "xmax": DATA.shape[1] / FS, "data": "a.fdt", "chanlocs": chan, "event": [], "epoch": [],
        "setname": "a", "icawinv": [], "icaweights": [], "icasphere": []}})
    return ["a.set", "a.fdt"]


def write_fif(root: Path) -> list[str]:
    info = mne.create_info(NAMES, FS, "eeg")
    mne.io.RawArray(DATA * 1e-6, info, verbose="ERROR").save(root / "a_raw.fif", verbose="ERROR")
    return ["a_raw.fif"]


def write_gdf(root: Path) -> list[str]:
    """Write a minimal GDF 1.25 file with one-second records."""
    n, fs, secs = 3, int(FS), DATA.shape[1] // int(FS)

    def fields(values: list[str], width: int) -> bytes:
        return b"".join(v.encode().ljust(width, b"\0") for v in values)

    head = b"GDF 1.25" + b"x".ljust(80) + b"y".ljust(80) + b"2020010100000000"
    head += np.int64(256 * (n + 1)).tobytes() + bytes(236 - 192)
    head += np.int64(secs).tobytes() + np.array([1, 1], "<u4").tobytes()
    head += np.uint32(n).tobytes()
    sig = fields(NAMES, 16) + bytes(80 * n) + fields(["uV"] * n, 8)
    sig += np.full(n, -3000.0).tobytes() + np.full(n, 3000.0).tobytes()
    sig += np.full(n, -32767, "<i8").tobytes() + np.full(n, 32767, "<i8").tobytes()
    sig += bytes(80 * n) + np.full(n, fs, "<u4").tobytes() + np.full(n, 3, "<u4").tobytes()
    sig += bytes(32 * n)
    raw = np.round(DATA / 3000 * 32767).astype("<i2").reshape(n, secs, fs).transpose(1, 0, 2)
    (root / "a.gdf").write_bytes(head + sig + raw.tobytes() + b"\x01" + bytes(7))
    return ["a.gdf"]


WRITERS = {"brainvision": write_brainvision, "eeglab": write_eeglab, "fif": write_fif,
           "gdf": write_gdf}


def strips(rate: float = 10.0, grid: bool = True, lines: int = 4) -> np.ndarray:
    """Draw ten seconds of EEG-like lines on a paper with one-second lines."""
    im = Image.new("RGB", (1500, 90 * lines + 40), "white")
    d = ImageDraw.Draw(im)
    if grid:
        for s in range(11):
            d.line([(s * 145 + 20, 0), (s * 145 + 20, im.height)], fill=(190, 190, 190))
    x = np.arange(20, 1471)
    t = (x - 20) / 145
    rng = np.random.default_rng(0)
    for k in range(lines):
        y = 65 + 90 * k + 14 * np.sin(2 * np.pi * rate * t + k) + rng.normal(0, 0.4, len(x))
        d.line(list(zip(x.tolist(), y.tolist(), strict=True)), fill=(150, 20, 20), width=2)
    return np.asarray(im)


def png(picture: np.ndarray, kind: str = "PNG") -> bytes:
    out = io.BytesIO()
    Image.fromarray(picture).save(out, kind)
    return out.getvalue()


def ole_file(streams: dict[str, bytes]) -> bytes:
    """Build the OLE container that PowerPoint 97-2003 files use."""
    end, free, fat_mark = 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFD

    def entry(name: str, kind: int, right: int, child: int, start: int, size: int) -> bytes:
        raw = (name + "\0").encode("utf-16-le") if name else b""
        return (raw.ljust(64, b"\0") + struct.pack("<HBBIII", len(raw), kind, 1, free, right, child)
                + bytes(36) + struct.pack("<IQ", start, size))

    chain, body = [fat_mark, end], b""
    listing = entry("Root Entry", 5, free, 1, end, 0)
    for i, (name, data) in enumerate(streams.items()):
        start, count = len(chain), -(-len(data) // 512)
        chain += [*range(start + 1, start + count), end]
        body += data.ljust(count * 512, b"\0")
        right = i + 2 if i + 1 < len(streams) else free
        listing += entry(name, 2, right, free, start, len(data))
    listing += entry("", 0, free, free, 0, 0) * (4 - 1 - len(streams))
    assert len(chain) <= 128 and all(len(d) >= 4096 for d in streams.values())
    head = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(16)
    head += struct.pack("<HHHHH", 0x3E, 3, 0xFFFE, 9, 6) + bytes(10)
    head += struct.pack("<IIIIIIII", 1, 1, 0, 4096, end, 0, end, 0)
    head += struct.pack("<109I", 0, *[free] * 108)
    fat = struct.pack("<128I", *chain, *[free] * (128 - len(chain)))
    return head + fat + listing + body


class TestFormats:
    @pytest.mark.parametrize("kind", list(WRITERS))
    def test_values_survive_and_report_is_complete(self, kind: str, tmp_path: Path) -> None:
        names = WRITERS[kind](tmp_path)
        with open_upload(tmp_path, names) as o:
            rec = o.recording
            assert rec.names == NAMES and rec.fs == pytest.approx(FS) and rec.known_unit
            np.testing.assert_allclose(rec.read(500, 700), DATA[:, 500:1200], atol=0.1)
        report = analyse_files(tmp_path, names)
        assert len(report["analysis_items"]) == len(report["afterlife_predictions"]) == 10
        assert len(report["story"]["scenes"]) == 8 and report["source"] == "signal"

    @pytest.mark.parametrize(("name", "word"), [
        ("a.vmrk", "VHDR"), ("a.fdt", "SET"), ("a.eeg", "VHDR"), ("a.xyz", "Desteklenmeyen"),
        ("a.gdf", "GDF"), ("a.cnt", "CNT"), ("a.raw", "RAW"), ("a.set", "SET"),
    ])
    def test_unusable_files_get_a_clear_message(self, name: str, word: str, tmp_path: Path) -> None:
        (tmp_path / name).write_bytes(b"garbage" * 50)
        with pytest.raises(RecordingError, match=word):
            analyse_files(tmp_path, [name])

    def test_missing_companion_is_named(self, tmp_path: Path) -> None:
        write_brainvision(tmp_path)
        (tmp_path / "a.eeg").unlink()
        with pytest.raises(RecordingError, match="birlikte ekle"):
            analyse_files(tmp_path, ["a.vhdr", "a.vmrk"])

    def test_ant_neuro_cnt_is_explained(self, tmp_path: Path) -> None:
        (tmp_path / "a.cnt").write_bytes(b"RIFF" + bytes(4000))
        with pytest.raises(RecordingError, match="ANT Neuro"):
            analyse_files(tmp_path, ["a.cnt"])

    def test_impossible_voltage_becomes_relative(self, tmp_path: Path) -> None:
        info = mne.create_info(NAMES, FS, "eeg")
        mne.io.RawArray(DATA, info, verbose="ERROR").save(tmp_path / "v_raw.fif", verbose="ERROR")
        report = analyse_files(tmp_path, ["v_raw.fif"])
        assert report["scenario"]["unit"] == "normalized"


class TestPictures:
    @pytest.mark.parametrize("rate", [4.0, 10.0])
    @pytest.mark.parametrize("grid", [True, False])
    def test_rhythm_is_recovered(self, rate: float, grid: bool) -> None:
        got = read_traces(strips(rate, grid))
        assert got is not None
        data, fs = got
        assert len(data) == 4
        power = np.abs(np.fft.rfft(data - data.mean(axis=1, keepdims=True), axis=1))
        peak = np.fft.rfftfreq(data.shape[1], 1 / fs)[power.argmax(axis=1)]
        np.testing.assert_allclose(peak, rate, rtol=0.06)

    def test_partly_flat_line_gives_a_full_report(self, tmp_path: Path) -> None:
        picture = strips(lines=3).copy()
        picture[:, 21:900] = 255
        for k in range(3):
            picture[64 + 90 * k: 66 + 90 * k, 20:900] = (150, 20, 20)
        (tmp_path / "a.png").write_bytes(png(picture))
        assert len(analyse_files(tmp_path, ["a.png"])["analysis_items"]) == 10

    def test_other_pictures_hold_no_signal(self) -> None:
        rng = np.random.default_rng(1)
        photo = rng.integers(0, 255, (400, 600, 3), dtype=np.uint8)
        blank = np.full((400, 600, 3), 255, dtype=np.uint8)
        ruled = blank.copy()
        ruled[100:102] = ruled[200:202] = 0
        page = Image.new("RGB", (900, 500), "white")
        for k in range(20):
            ImageDraw.Draw(page).text((30, 20 + 22 * k), "The patient was awake and calm. " * 4,
                                      fill="black")
        assert [read_traces(p) for p in (photo, blank, ruled, np.asarray(page))] == [None] * 4

    @pytest.mark.parametrize("kind", ["PNG", "JPEG", "WEBP", "GIF"])
    def test_picture_report_never_claims_death(self, kind: str, tmp_path: Path) -> None:
        name = f"a.{kind.lower()}"
        (tmp_path / name).write_bytes(png(strips(), kind))
        report = analyse_files(tmp_path, [name])
        assert report["source"] == "picture" and report["verdict"]["death"] == "unclear"
        assert report["prediction"]["confidence"] <= 0.35
        assert report["document"]["traces"] == 4
        assert len(report["analysis_items"]) == len(report["afterlife_predictions"]) == 10


class TestDocuments:
    def test_pdf_picture_is_analysed(self, tmp_path: Path) -> None:
        Image.fromarray(strips()).save(tmp_path / "a.pdf")
        report = analyse_files(tmp_path, ["a.pdf"])
        assert report["document"]["pages"] == 1 and report["document"]["traces"] == 4

    def test_pdf_drawn_lines_are_analysed(self, tmp_path: Path) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 4))
        t = np.arange(0, 10, 0.01)
        for k in range(3):
            ax.plot(t, np.sin(2 * np.pi * 6 * t + k) + 4 * k, lw=0.6)
        ax.axis("off")
        with plt.rc_context({"path.simplify": False}):
            fig.savefig(tmp_path / "v.pdf")
        plt.close(fig)
        with (tmp_path / "v.pdf").open("rb") as f:
            info, rec = open_document(f, "v.pdf")
        assert rec is not None and info["traces"] == 3

    def test_pptx_text_and_terms(self, tmp_path: Path) -> None:
        def pptx(name: str, picture: bool) -> None:
            with zipfile.ZipFile(tmp_path / name, "w") as z:
                z.writestr("ppt/slides/slide1.xml",
                           "<p><a:t>Burst suppression</a:t><a:t>&amp; koma</a:t></p>")
                if picture:
                    z.writestr("ppt/media/image1.png", png(strips()))

        pptx("text.pptx", False)
        pptx("eeg.pptx", True)
        plain = analyse_files(tmp_path, ["text.pptx"])
        assert plain["no_signal"] and "analysis_items" not in plain
        assert plain["document"]["excerpt"] == "Burst suppression & koma"
        assert {"Koma", "Patlama-baskılanma"} <= {x["title_tr"] for x in plain["document"]["terms"]}
        assert analyse_files(tmp_path, ["eeg.pptx"])["source"] == "picture"

    def test_old_powerpoint(self, tmp_path: Path) -> None:
        def atom(kind: int, body: bytes, ver: int = 0) -> bytes:
            return struct.pack("<HHI", ver, kind, len(body)) + body

        text = atom(4000, "Nöbet".encode("utf-16-le")) + atom(4008, b"cardiac arrest")
        art = atom(0xF01E, bytes(17) + png(strips()), 0x6E00)
        (tmp_path / "a.ppt").write_bytes(ole_file({
            "PowerPoint Document": atom(1006, text, 0xF).ljust(5000, b"\0"), "Pictures": art}))
        report = analyse_files(tmp_path, ["a.ppt"])
        assert report["source"] == "picture" and report["document"]["pages"] == 1
        assert {"Nöbet", "Kalp durması"} <= {x["title_tr"] for x in report["document"]["terms"]}

    @pytest.mark.parametrize("name", ["a.pdf", "a.pptx", "a.ppt", "a.png", "a.jpg", "a.webp"])
    @pytest.mark.parametrize("content", [b"", b"not a document" * 30])
    def test_broken_documents(self, name: str, content: bytes, tmp_path: Path) -> None:
        (tmp_path / name).write_bytes(content)
        with pytest.raises(RecordingError):
            analyse_files(tmp_path, [name])


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr("tempfile.gettempdir", lambda: str(tmp_path))
    return TestClient(create_app(Settings()))


class TestUploads:
    def test_pieces_resume_and_analyse(self, client: TestClient, tmp_path: Path) -> None:
        src = tmp_path / "src"
        src.mkdir()
        names = write_brainvision(src)
        body = [(src / n).read_bytes() for n in names]
        plan = {"files": [{"name": n, "size": len(b)} for n, b in zip(names, body, strict=True)]}
        key = client.post("/api/uploads", json=plan).json()["id"]
        url = f"/api/uploads/{key}"
        assert client.post(url + "/analyze").status_code == 409
        for i, b in enumerate(body):
            for at in range(0, len(b), 9000):
                r = client.put(f"{url}/{i}?offset={at}", content=b[at: at + 9000])
                assert r.json()["received"] == min(len(b), at + 9000)
            assert client.put(f"{url}/{i}?offset=0", content=b"x").status_code == 409
            assert client.put(f"{url}/{i}?offset={len(b)}", content=b"x").status_code == 413
        assert client.get(url).json()["received"] == [len(b) for b in body]
        report = client.post(url + "/analyze").json()
        assert report["filename"] == "a.vhdr" and len(report["analysis_items"]) == 10
        assert client.delete(url).json() == {"ok": True}
        assert client.get(url).status_code == 404

    def test_total_limit_is_ten_gigabytes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr("shutil.disk_usage", lambda _: type("U", (), {"free": 10**12}))
        store = UploadStore(tmp_path / "up")
        half = MAX_TOTAL_BYTES // 2
        assert MAX_TOTAL_BYTES == 10 * 1024**3
        store.create([("a.edf", half), ("b.edf", half)])
        with pytest.raises(UploadError, match="10 GB"):
            store.create([("a.edf", half), ("b.edf", half + 1)])

    def test_names_cannot_leave_the_folder(self) -> None:
        assert safe_name("../../etc/passwd") == "etc/passwd"
        assert safe_name("C:\\x\\rec.mff\\signal1.bin") == "C_/x/rec.mff/signal1.bin"
        for bad in ("..", "/", "...", ""):
            with pytest.raises(UploadError):
                safe_name(bad)

    def test_single_file_endpoint_reads_the_new_types(self, client: TestClient) -> None:
        r = client.post("/api/analyze-upload", files={"file": ("a.png", png(strips()))})
        assert r.status_code == 200 and r.json()["source"] == "picture"
        r = client.post("/api/analyze-upload", files={"file": ("a.vmrk", b"x")})
        assert r.status_code == 400 and "VHDR" in r.json()["detail"]

    def test_upload_needs_the_key(self) -> None:
        locked = TestClient(create_app(Settings(api_key="k" * 16)))
        assert locked.post("/api/uploads", json={"files": [{"name": "a", "size": 1}]}
                           ).status_code == 401
        assert locked.put(f"/api/uploads/{'0' * 32}/0", content=b"x").status_code == 401
