"""Read PDF, picture and PowerPoint files: their text, and any EEG traces in them."""

from __future__ import annotations

import html
import io
import re
import struct
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from limbo_ghost.data.pictures import MAX_WIDTH, read_traces
from limbo_ghost.data.recording import Recording, RecordingError

IMAGES: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".gif")
DOCUMENTS: tuple[str, ...] = (".pdf", *IMAGES, ".ppt", ".pptx")
MAX_BYTES: int = 512 * 1024**2
MAX_PICTURES: int = 60
MAX_PAGES: int = 400
MAX_TEXT: int = 2_000_000

# pattern, Turkish name and meaning, English name and meaning
TERMS: tuple[tuple[str, str, str, str, str], ...] = (
    (r"burst.{0,3}suppress|patlama.{0,3}bask", "Patlama-baskılanma",
     "Kısa dalga patlamaları uzun sessizliklerle yer değiştirir; ağır etkilenmede ya da derin "
     "anestezide görülür.", "Burst suppression",
     "Short bursts alternate with silence; seen in severe injury or deep anaesthesia."),
    (r"isoelectric|electrocerebral|izoelektrik|flat.?line", "İzoelektrik (düz) çizgi",
     "Ölçülebilir beyin dalgası yok. Nedeni tek başına EEG'den anlaşılamaz.", "Isoelectric line",
     "No measurable brain waves. EEG alone cannot tell why."),
    (r"suppress|baskılan", "Baskılanma", "Beyin dalgaları belirgin biçimde zayıflamış.",
     "Suppression", "Brain waves are markedly weakened."),
    (r"cardiac arrest|kalp durma|kardiyak arrest", "Kalp durması",
     "Kan akışı kesilir; beyin saniyeler içinde yavaşlar, sonra susabilir.", "Cardiac arrest",
     "Blood flow stops; the brain slows within seconds and may fall silent."),
    (r"hypoxi|hipoksi|ischa?emi|iskemi", "Oksijensiz kalma",
     "Beyne yeterli oksijen ya da kan gitmemesi.", "Lack of oxygen",
     "Too little oxygen or blood reaches the brain."),
    (r"seizure|epilep|nöbet", "Nöbet", "Sinir hücrelerinin aşırı ve eş zamanlı ateşlemesi.",
     "Seizure", "Nerve cells firing too strongly and together."),
    (r"periodic discharge|periyodik", "Periyodik boşalım",
     "Düzenli aralıklarla tekrarlayan keskin dalgalar.", "Periodic discharges",
     "Sharp waves repeating at regular intervals."),
    (r"\bcoma\b|comatose|\bkoma\b", "Koma", "Uyandırılamayan derin bilinç kaybı.", "Coma",
     "Deep unconsciousness from which a person cannot be woken."),
    (r"reactiv|reaktiv", "Tepkisellik", "Ses ya da dokunuşa beyin dalgalarının yanıt vermesi.",
     "Reactivity", "Brain waves respond to sound or touch."),
    (r"\brem\b", "REM uykusu", "Rüyaların en canlı olduğu uyku evresi.", "REM sleep",
     "The sleep stage with the most vivid dreams."),
    (r"\balpha\b|\balfa\b", "Alfa dalgası", "Gözler kapalı, sakin uyanıklıkta belirginleşir.",
     "Alpha waves", "Clear in calm wakefulness with closed eyes."),
    (r"\bdelta\b", "Delta dalgası", "Derin uykunun yavaş dalgası; uyanıkken sorun belirtebilir.",
     "Delta waves", "Slow waves of deep sleep; when awake they may signal a problem."),
    (r"anesth|anaesth|anestezi|sedat|sedasyon", "Anestezi / sedasyon",
     "İlaçla sağlanan uyku benzeri durum; EEG'yi yavaşlatır.", "Anaesthesia / sedation",
     "A sleep-like state caused by drugs; it slows the EEG."),
)


def _picture(data: bytes | BinaryIO) -> np.ndarray | None:
    """Decode a picture on white paper, scaled to a workable width."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data) if isinstance(data, bytes) else data) as im:
            if im.width * im.height > 120_000_000:
                return None
            im.draft("RGB", (MAX_WIDTH, MAX_WIDTH))
            rgba = im.convert("RGBA")
            if rgba.width > MAX_WIDTH:
                size = (MAX_WIDTH, max(1, rgba.height * MAX_WIDTH // rgba.width))
                rgba = rgba.resize(size, Image.Resampling.LANCZOS)
            paper = Image.new("RGBA", rgba.size, "white")
            return np.asarray(Image.alpha_composite(paper, rgba).convert("RGB"))
    except (OSError, ValueError, SyntaxError, struct.error, Image.DecompressionBombError):
        return None


def _drawn_lines(page: Any, reader: Any) -> np.ndarray | None:
    """Paint long polylines of a PDF page: EEG software prints traces that way."""
    from PIL import Image, ImageDraw
    from pypdf.generic import ContentStream

    content = page.get_contents()
    if content is None:
        return None
    lines: list[list[tuple[float, float]]] = []
    now, saved = np.eye(3), []
    for args, op in ContentStream(content, reader).operations:
        if op == b"q":
            saved.append(now)
        elif op == b"Q" and saved:
            now = saved.pop()
        elif op == b"cm":
            a, b, c, d, e, f = (float(v) for v in args)
            now = np.array([[a, b, 0], [c, d, 0], [e, f, 1]]) @ now
        elif op in {b"m", b"l"}:
            x, y, _ = np.array([float(args[0]), float(args[1]), 1.0]) @ now
            if op == b"m" or not lines:
                lines.append([])
            lines[-1].append((float(x), float(y)))
    lines = [ln for ln in lines if len(ln) >= 100]
    if not lines:
        return None
    pts = np.concatenate([np.array(ln) for ln in lines])
    low, span = pts.min(axis=0), np.ptp(pts, axis=0)
    if span[0] <= 0:
        return None
    k = 1800 / span[0]
    height = int(min(4000, span[1] * k)) + 60
    im = Image.new("RGB", (1860, height), "white")
    draw = ImageDraw.Draw(im)
    for ln in lines:
        draw.line([((x - low[0]) * k + 30, height - 30 - (y - low[1]) * k) for x, y in ln],
                  fill="black", width=2)
    return np.asarray(im)


def _pdf(f: BinaryIO) -> tuple[str, int, Iterator[np.ndarray | None]]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(f)
        if reader.is_encrypted and not reader.decrypt(""):
            raise RecordingError("PDF parola korumalı; parolasını kaldırıp yeniden yükle.")
        pages = list(reader.pages[:MAX_PAGES])
        count = len(reader.pages)
    except RecordingError:
        raise
    except Exception as exc:
        raise RecordingError("PDF okunamadı; dosya bozuk olabilir.") from exc
    parts, total = [], 0
    for page in pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            continue
        total += len(parts[-1])
        if total > MAX_TEXT:
            break

    def pictures() -> Iterator[np.ndarray | None]:
        for page in pages:
            try:
                for item in page.images:
                    yield _picture(item.data)
                yield _drawn_lines(page, reader)
            except Exception:
                yield None

    return "\n".join(parts), count, pictures()


def _pptx(f: BinaryIO) -> tuple[str, int, Iterator[np.ndarray | None]]:
    try:
        z = zipfile.ZipFile(f)
        infos = {i.filename: i for i in z.infolist() if i.file_size < 100 * 1024**2}
        slides = sorted((n for n in infos if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                        key=lambda n: int(re.findall(r"\d+", n)[-1]))
        if not slides:
            raise RecordingError("PPTX okunamadı; dosya bozuk olabilir.")
        text = "\n".join(
            " ".join(html.unescape(t) for t in
                     re.findall(r"<a:t>([^<]*)</a:t>", z.read(n).decode("utf-8", "replace")))
            for n in slides[:MAX_PAGES])
    except (zipfile.BadZipFile, OSError, EOFError, NotImplementedError, RuntimeError) as exc:
        raise RecordingError("PPTX okunamadı; dosya bozuk olabilir.") from exc
    media = [n for n in infos if n.startswith("ppt/media/") and Path(n).suffix.lower() in IMAGES]

    def pictures() -> Iterator[np.ndarray | None]:
        for n in media:
            try:
                yield _picture(z.read(n))
            except (zipfile.BadZipFile, OSError, EOFError):
                yield None

    return text, len(slides), pictures()


def _ppt(f: BinaryIO) -> tuple[str, int, Iterator[np.ndarray | None]]:
    """Read a PowerPoint 97-2003 file: text atoms and embedded PNG/JPEG pictures."""
    import olefile

    try:
        ole = olefile.OleFileIO(f)
        body = ole.openstream("PowerPoint Document").read()
        art = ole.openstream("Pictures").read() if ole.exists("Pictures") else b""
    except Exception as exc:
        raise RecordingError("PPT okunamadı; dosya bozuk ya da parola korumalı olabilir.") from exc
    texts, slides, pos = [], 0, 0
    while pos + 8 <= len(body):
        ver, kind, size = struct.unpack_from("<HHI", body, pos)
        pos += 8
        slides += kind == 1006
        if ver & 0xF == 0xF:
            continue  # a container: walk into it
        if kind == 4000:
            texts.append(body[pos: pos + size].decode("utf-16-le", "replace"))
        elif kind == 4008:
            texts.append(body[pos: pos + size].decode("latin-1"))
        pos += size

    def pictures() -> Iterator[np.ndarray | None]:
        at = 0
        while at + 8 <= len(art):
            _, _, size = struct.unpack_from("<HHI", art, at)
            blob = art[at + 8: at + 8 + size]
            starts = [i for i in (blob.find(b"\x89PNG", 0, 64), blob.find(b"\xff\xd8\xff", 0, 64))
                      if i >= 0]
            yield _picture(blob[min(starts):]) if starts else None
            at += 8 + size

    return "\n".join(texts).replace("\r", "\n"), slides, pictures()


def open_document(f: BinaryIO, filename: str) -> tuple[dict[str, Any], Recording | None]:
    """Read a document.

    Returns:
        A summary for the page, and the approximate recording read from its
        clearest EEG picture (``None`` when it shows no traces).
    """
    suffix = Path(filename).suffix.lower()
    size = f.seek(0, io.SEEK_END)
    f.seek(0)
    if size == 0:
        raise RecordingError("Dosya boş.")
    if size > MAX_BYTES:
        raise RecordingError("Belge ve görseller en fazla 512 MB olabilir.")
    if suffix in IMAGES:
        pic = _picture(f)
        if pic is None:
            raise RecordingError("Görsel okunamadı; dosya bozuk ya da çok büyük olabilir.")
        text, pages, pictures = "", 1, iter([pic])
    else:
        text, pages, pictures = {".pdf": _pdf, ".pptx": _pptx, ".ppt": _ppt}[suffix](f)
    seen, best = 0, None
    for pic in pictures:
        if pic is None:
            continue
        seen += 1
        got = read_traces(pic)
        if got is not None and (best is None or got[0].size > best[0].size):
            best = got
        if seen >= MAX_PICTURES:
            break
    low = text.lower()
    terms = []
    for pattern, tr, text_tr, en, text_en in TERMS:
        hits = len(re.findall(pattern, low))
        if hits:
            terms.append({"count": hits, "title_tr": tr, "text_tr": text_tr,
                          "title_en": en, "text_en": text_en})
    terms.sort(key=lambda t: -t["count"])
    info = {
        "filename": filename, "kind": suffix[1:], "pages": pages, "pictures": seen,
        "traces": 0 if best is None else len(best[0]), "words": len(text.split()),
        "excerpt": re.sub(r"\s+", " ", text).strip()[:400], "terms": terms[:8],
    }
    if best is None:
        return info, None
    data, fs = best
    rec = Recording([f"Çizgi {i + 1}" for i in range(len(data))], fs, data.shape[1],
                    lambda a, n: data[:, a: a + n], known_unit=True, unit="normalized",
                    source="picture", notes=["picture"])
    return info, rec
