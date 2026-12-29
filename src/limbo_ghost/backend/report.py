"""From an opened recording to a complete bilingual report.

This module has no web dependency: the FastAPI server and the browser build of
the site both call :func:`analyse_recording` and get the same answer.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from limbo_ghost.backend import journeys, portrait
from limbo_ghost.backend.narratives import build_expert, build_story, clock, fit_readings
from limbo_ghost.data.recording import Recording, RecordingError
from limbo_ghost.data.scenario_samples import SPECIAL, make_sample
from limbo_ghost.models.scenario import (
    SCENARIOS,
    classify_scenario,
    evidence_for,
    pick_eeg_channels,
    to_microvolts,
)
from limbo_ghost.processing.pipeline import ProcessingConfig, ProcessingPipeline

RESEARCH_NOTICE: str = (
    "FOR RESEARCH & EDUCATIONAL USE ONLY. NOT INTENDED FOR CLINICAL "
    "DIAGNOSIS OR PATIENT CARE (SaMD/FDA/CE MDR Exempt)."
)
EPOCH_S: int = 30          # the standard length for scoring sleep EEG
MAX_EPOCHS: int = 480      # four hours without gaps; longer files are sampled evenly
MAX_USED_CHANNELS: int = 16

PROFILES: dict[str, dict[str, Any]] = {
    "terminal": {
        "tr": "Ölüm eşiği", "en": "Threshold of death",
        "keywords": (
            "ölüm", "olüm", "death", "terminal", "kalp dur", "arrest", "dying", "son an",
            "son nefes", "near death", "nde", "hipoksi", "hypox", "flatline", "izoelektrik",
            "isoelect", "resus", "cpr", "asistol", "asystole", "ağrı", "endo", "life review",
            "afterlife", "eşik", "ölme", "ölü", "kardiyak",
        ),
        "cardio_tr": "Kalp durması sonrası zaman penceresi kritiktir: ilk saniyelerdeki dalga ile sonraki düzleşme farklı anlam taşır.",
        "cardio_en": "After cardiac arrest, timing is critical: early seconds and later flattening can mean different things.",
    },
    "epilepsy": {
        "tr": "Nöbet benzeri", "en": "Seizure-like",
        "keywords": (
            "epilep", "seizur", "nöbet", "novbet", "ictal", "interictal", "konvül", "konvul",
            "convuls", "spike", "absans", "absence", "jackson", "status epilepticus", "kramp",
            "fit",
        ),
        "cardio_tr": "Nöbet sırasında kalp hızı ve oksijen değişebilir; kardiyo-nöral bağlam yorumu etkiler.",
        "cardio_en": "Heart rate and oxygen can shift during a seizure; cardio-neural context affects interpretation.",
    },
    "sleep": {
        "tr": "Uyku (rüyasız)", "en": "Sleep (dreamless)",
        "keywords": (
            "uyku", "uyk", "sleep", "nrem", "slow wave", "yavaş dalga", "delta", "k complex",
            "evre", "stage", "insomnia", "uykusuz",
        ),
        "cardio_tr": "Uykuda kalp hızı ve solunum yavaşlar; bu fizyolojik bağlam ölüm sürecinden ayrı tutulmalıdır.",
        "cardio_en": "Heart rate and breathing slow during sleep; this physiology is distinct from the dying process.",
    },
    "dream": {
        "tr": "Rüya (REM)", "en": "Dream (REM)",
        "keywords": (
            "rem", "rüya", "ruya", "dream", "lucid",
        ),
        "cardio_tr": "REM uykusunda kalp hızı ve solunum düzensizleşebilir; bu, uykunun beklenen bir özelliğidir.",
        "cardio_en": "Heart rate and breathing can become irregular in REM sleep; this is an expected feature.",
    },
    "anesthesia": {
        "tr": "Anestezi / koma benzeri", "en": "Anaesthesia / coma-like",
        "keywords": (
            "anest", "anestezi", "sedasyon", "sedat", "propofol", "koma", "coma", "bilinçsiz",
            "unconscious", "yoğun bakım", "icu", "ventilat", "genel anestezi", "narkoz",
        ),
        "cardio_tr": "Anestezi ve yoğun bakımda kalp/dolaşım desteklenir; bu bağlam ölüm süreciyle karıştırılmamalıdır.",
        "cardio_en": "Under anesthesia/ICU care circulation is supported; this context must not be confused with dying.",
    },
    "meditation": {
        "tr": "Meditasyon benzeri", "en": "Meditation-like",
        "keywords": (
            "medit", "meditasyon", "mindful", "zen", "samadhi", "trance", "trans", "hipno",
            "hypno", "psychedel", "değişmiş bilinç", "bilineç", "bilinç geniş",
        ),
        "cardio_tr": "Derin nefes ve sakinlik kalp ritmini yavaşlatabilir; bu durum kardiyak arrestten farklıdır.",
        "cardio_en": "Deep breathing and calm can slow heart rhythm; this differs from cardiac arrest.",
    },
    "normal": {
        "tr": "Uyanık beyin", "en": "Awake brain",
        "keywords": (
            "normal", "uyanık", "awake", "baseline", "dinlenme", "rest", "sağlıklı", "saglikli",
            "healthy", "kontrol", "control", "alpha", "alfa", "göz", "eyes",
        ),
        "cardio_tr": "Normal uyanık kayıtta kalp-dolaşım desteği yerindedir; ölüm eşiği bağlamı bulunmaz.",
        "cardio_en": "In a normal awake recording circulation is intact; no death-threshold context is present.",
    },
    "other": {
        "tr": "Belirsiz", "en": "Undecided",
        "keywords": (),
        "cardio_tr": "Kardiyo-nöral zaman penceresi yorumu, kaydın hangi fizyolojik durumda alındığına bağlıdır.",
        "cardio_en": "Cardio-neural timing interpretation depends on the physiological context of the recording.",
    },
}


def title_hint(title: str, filename: str) -> tuple[str, str] | None:
    """Return ``(scenario, matched word)`` if the title names a scenario."""
    def norm(value: str) -> str:
        lowered = value.replace("İ", "i").replace("I", "ı").lower()
        return lowered.translate(str.maketrans("ğışöçü", "gisocu"))

    text = re.sub(r"[^a-z0-9]+", " ", norm(f"{title} {Path(filename).stem}"))
    for key in ("terminal", "epilepsy", "anesthesia", "dream", "sleep", "meditation", "normal"):
        for kw in PROFILES[key]["keywords"]:
            # Match at a word start; very short words must match completely.
            tail = r"\b" if len(kw) <= 4 else ""
            if re.search(rf"\b{re.escape(norm(kw))}{tail}", text):
                return key, kw
    return None


def _name_state(key: str, title: str, filename: str, override: str) -> dict[str, Any]:
    """Name the recording: manual choice, else the signal. A title never decides."""
    conflict, source = None, "signal"
    reason_tr, reason_en = "Sinyalin kendisinden tanındı", "Recognised from the signal itself"
    hint = title_hint(title, filename)
    if override != "auto":
        key, source = override, "manual"
        reason_tr, reason_en = "Türü sen seçtin", "You chose the type"
    elif key == "other":
        reason_tr, reason_en = "Sinyal tek bir hale benzemiyor", "The signal fits no single state"
    if source == "signal" and hint and hint[0] != key:
        conflict = hint[0]
    prof = PROFILES[key]
    return {"key": key, "label_tr": prof["tr"], "label_en": prof["en"], "source": source,
            "reason_tr": reason_tr, "reason_en": reason_en, "title_conflict": conflict}


# ---------------------------------------------------------------- the survey


def _good_channels(x: np.ndarray) -> list[int]:
    """Leave out dead or wildly noisy channels when better ones exist."""
    sd = np.std(x, axis=-1)
    alive = sd > 0.05
    if not alive.any():
        return list(range(len(x)))
    mid = float(np.median(sd[alive]))
    good = np.flatnonzero(alive & (sd < 8 * mid) & (sd > mid / 50))
    return good.tolist() or list(range(len(x)))


def _smooth(keys: list[str]) -> list[str]:
    """Let neighbours outvote single odd epochs; never hide a seizure or silence."""
    out = []
    for i, key in enumerate(keys):
        near = Counter(keys[max(0, i - 2): i + 3])
        best = max(near, key=lambda k: (near[k], k == key))
        out.append(key if key in {"epilepsy", "terminal"} else
                   best if best not in {"epilepsy", "terminal"} else key)
    return out


class _Reader:
    """Reads epochs as clean, resampled microvolt arrays."""

    def __init__(self, rec: Recording) -> None:
        eeg = pick_eeg_channels(rec.names)
        if len(eeg) > MAX_USED_CHANNELS:
            eeg = [eeg[i] for i in np.linspace(0, len(eeg) - 1, MAX_USED_CHANNELS).astype(int)]
        self.rec, self.eeg = rec, eeg
        self.factor, self.unit = 1.0, "uV"
        self.ratio: Fraction | None = None
        self.fs = rec.fs
        if rec.fs < 100 or rec.fs > 520:
            self.ratio = Fraction(250.0 / rec.fs).limit_denominator(200)
            self.fs = rec.fs * float(self.ratio)
        # Decide unit and usable channels on pieces spread over the whole file.
        n = min(rec.n_samples, int(10 * rec.fs))
        at = np.unique(np.linspace(0, rec.n_samples - n, 6).astype(int))
        probe = np.hstack([self._raw(int(a), n) for a in at])
        if not rec.known_unit:
            scaled, self.unit = to_microvolts(probe)
            self.factor = {"V": 1e6, "normalized": 20.0}.get(self.unit, 1.0)
            probe = scaled
        if rec.unit:
            self.unit = rec.unit
        good = _good_channels(probe - np.median(probe, axis=-1, keepdims=True))
        self.eeg = [self.eeg[i] for i in good]
        self.names = [rec.names[i] for i in self.eeg]

    def _raw(self, first: int, count: int) -> np.ndarray:
        x = self.rec.read(first, count)[self.eeg]
        return np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    def read(self, start_s: float, length_s: float) -> np.ndarray:
        """Return ``(channels, samples)`` in microvolts at ``self.fs``."""
        first = max(0, int(start_s * self.rec.fs))
        x = self._raw(first, min(int(length_s * self.rec.fs), self.rec.n_samples - first))
        x = (x - np.median(x, axis=-1, keepdims=True)) * self.factor
        if self.ratio is not None:
            x = resample_poly(x, self.ratio.numerator, self.ratio.denominator, axis=-1)
        return x


def _survey(reader: _Reader) -> dict[str, Any]:
    """Score the whole recording epoch by epoch and decide what it holds."""
    total = reader.rec.duration_s
    if total <= 3 * EPOCH_S:
        data = reader.read(0, total)
        whole = classify_scenario(data, reader.fs, known_unit=True)
        spans, step = [], int(4 * reader.fs)
        size = min(data.shape[1], 2 * step)
        for a in range(0, data.shape[1] - size + 1, step):
            part = classify_scenario(data[:, a: a + size], reader.fs, known_unit=True)
            if whole["key"] == "anesthesia" and part["key"] == "terminal":
                part["key"] = "anesthesia"  # a pause between bursts, not an end
            spans.append({"t": round(a / reader.fs, 2), "end": round((a + size) / reader.fs, 2),
                          "key": part["key"], "confidence": part["confidence"]})
        return {"key": whole["key"], "result": whole, "timeline": spans, "focus": (0.0, total),
                "found": [{"key": whole["key"], "share": 1.0, "first_s": 0.0}], "coverage": 1.0}

    count = int(total // EPOCH_S)
    starts = np.arange(count) * float(EPOCH_S)
    if total - count * EPOCH_S > 5:
        starts = np.append(starts, total - EPOCH_S)
    if starts.size > MAX_EPOCHS:
        # Keep the ending complete: that is where a fading would show.
        head = starts[np.linspace(0, starts.size - 11, MAX_EPOCHS - 10).astype(int)]
        starts = np.concatenate((head, starts[-10:]))
    coverage = min(1.0, starts.size * EPOCH_S / total)

    first = [classify_scenario(reader.read(s, EPOCH_S), reader.fs, known_unit=True)
             for s in starts]
    loud = [r["features"]["rms_uv"] for r in first if r["features"]["suppressed"] < 0.5]
    baseline = float(np.median(loud)) if loud else None
    parts = []
    for s, r in zip(starts, first, strict=True):
        strong = baseline and r["features"]["rms_uv"] > 1.6 * baseline
        parts.append(classify_scenario(reader.read(s, EPOCH_S), reader.fs, baseline, True)
                     if strong else r)
    keys = _smooth([p["key"] for p in parts])

    # Silence means an ending only if nothing comes back after it.
    tail = len(keys)
    while tail and (keys[tail - 1] == "terminal" or parts[tail - 1]["unit"] == "empty"):
        tail -= 1
    silent_end = any(k == "terminal" for k in keys[tail:])
    keys = [k if k != "terminal" or i >= tail else "other" for i, k in enumerate(keys)]

    timeline = [{"t": float(s), "end": float(min(total, s + EPOCH_S)), "key": k,
                 "confidence": p["confidence"]}
                for s, k, p in zip(starts, keys, parts, strict=True)]
    tally = Counter(keys)
    found = [
        {"key": k, "share": round(n / len(keys), 4),
         "first_s": next(x["t"] for x in timeline if x["key"] == k)}
        for k, n in tally.most_common()
        if k in {"terminal", "epilepsy"} or n >= max(2, 0.02 * len(keys))
    ] or [{"key": "other", "share": 1.0, "first_s": 0.0}]
    named = [f["key"] for f in found if f["key"] != "other"]
    if silent_end:
        key = "terminal"
    elif "epilepsy" in named:
        key = "epilepsy"
    else:
        key = named[0] if named and tally[named[0]] >= 0.15 * len(keys) else "other"

    # The part shown and measured in detail: the clearest example of the state.
    if key == "terminal":
        at = max(0.0, float(starts[tail] if tail < len(starts) else starts[-1]) - 30)
        length = min(90.0, total - at)
        result = classify_scenario(reader.read(at, length), reader.fs, known_unit=True)
        result["scores"]["terminal"] = max(result["scores"]["terminal"], 0.6)
        result["confidence"] = result["scores"]["terminal"]
        focus = (at, length)
    else:
        same = [i for i, k in enumerate(keys) if k == key and parts[i]["key"] == key]
        best = max(same or range(len(keys)), key=lambda i: parts[i]["scores"].get(key, 0.0))
        result = parts[best]
        focus = (float(starts[best]), float(min(EPOCH_S, total - starts[best])))
    return {"key": key, "result": result, "timeline": timeline, "found": found,
            "coverage": round(coverage, 4), "focus": focus}


# --------------------------------------------------------------- the verdict


def _stops_abruptly(data: np.ndarray, fs: float) -> bool:
    """Tell a pulled cable (gone within a second) from a voltage that fades."""
    step = max(1, int(0.5 * fs))
    n = data.shape[1] // step
    if n < 6:
        return False
    level = np.median(np.std(data[:, : n * step].reshape(len(data), n, step), axis=-1), axis=0)
    active = float(np.percentile(level, 80))
    loud = np.flatnonzero(level > 0.6 * active)
    if active < 3 or loud.size == 0 or loud[-1] >= n - 3:
        return False
    return bool(np.all(level[loud[-1] + 2:] < 0.12 * active))


def _picture_verdict(key: str) -> dict[str, str]:
    """A picture has no volts and no certain clock, so it never settles the question."""
    label = PROFILES[key]
    near_tr = "tek bir hale oturmuyor" if key == "other" else f"en çok “{label['tr']}” haline benziyor"
    near_en = "fits no single state" if key == "other" else f"looks most like “{label['en']}”"
    return {
        "death": "unclear", "title_tr": "Resimden ölüm izi için kesin karar verilemez",
        "title_en": "A picture cannot settle whether a dying pattern is present",
        "text_tr": f"Dalgalar resimdeki çizgilerden yaklaşık olarak okundu; çizgi {near_tr}. Gerçek "
                   "gerilim ve süre bilinmiyor. Kesin analiz için kaydın kendi dosyasını yükle.",
        "text_en": f"The waves were read approximately from drawn lines; the line {near_en}. True "
                   "voltage and time are unknown. Upload the recording itself for a firm analysis.",
    }


def _verdict(key: str, source: str, result: dict[str, Any], abrupt: bool,
             found: list[dict[str, Any]]) -> dict[str, str]:
    """Say plainly whether a dying pattern is present, and what else was found."""
    f = result["features"]
    if source == "manual" and key == "terminal" and result["key"] != "terminal":
        return {
            "death": "no", "title_tr": "Sinyalde ölüm süreci izi yok",
            "title_en": "No dying pattern in the signal",
            "text_tr": "Türü sen “ölüm eşiği” seçtin; ölçümler bunu desteklemiyor.",
            "text_en": "You chose “threshold of death”; the measurements do not support it.",
        }
    if key == "terminal":
        if abrupt:
            return {
                "death": "unclear", "title_tr": "Ölüm izi belirsiz: sinyal aniden kesiliyor",
                "title_en": "Dying pattern unclear: the signal stops at once",
                "text_tr": "Gerilim bir saniye içinde yok oluyor. Çıkan bir kablo da böyle görünür; "
                           "sönen bir beyin genellikle önce yavaşlar.",
                "text_en": "The voltage vanishes within a second. An unplugged cable looks the "
                           "same; a fading brain usually slows down first.",
            }
        if f["suppressed"] > 0.95:
            return {
                "death": "unclear", "title_tr": "Beyin sessizliği var, nedeni bu kayıttan bilinemez",
                "title_en": "Electrical silence, cause unknown from this recording",
                "text_tr": "Kaydın tamamı 10 µV altında. Ölümde görülür; derin anestezi, aşırı "
                           "soğuma ve bağlı olmayan elektrot da aynı izi verir.",
                "text_en": "The whole recording stays under 10 µV. This is seen in death; deep "
                           "anaesthesia, severe cooling and a loose electrode look the same.",
            }
        return {
            "death": "yes", "title_tr": "Ölüm sürecine benzeyen iz var",
            "title_en": "A pattern resembling the dying process is present",
            "text_tr": "Dalgalar zayıflıyor, ardından geri gelmeyen bir sessizlik başlıyor. "
                       "EEG tek başına ölümü kanıtlamaz; hekim muayenesi gerekir.",
            "text_en": "The waves weaken and a silence follows that does not lift. EEG alone does "
                       "not prove death; that needs a physician's examination.",
        }
    if result["unit"] == "empty":
        return {
            "death": "unclear", "title_tr": "Kayıtta sinyal yok",
            "title_en": "There is no signal in this recording",
            "text_tr": "Değerler tam sıfır. Sessiz bir beyinde bile cihaz gürültüsü ölçülür; bu "
                       "yüzden kablo takılı değil ya da dosya boş olabilir. Ölüm yorumu yapılmadı.",
            "text_en": "The values are exactly zero. Even a silent brain leaves device noise, so "
                       "the cable may be off or the file empty. No reading about death was made.",
        }
    label = PROFILES[key]
    others = [PROFILES[x["key"]] for x in found if x["key"] not in {key, "other"}]
    also_tr = f" Kayıtta ayrıca: {', '.join(o['tr'] for o in others)}." if others else ""
    also_en = f" Also present: {', '.join(o['en'] for o in others)}." if others else ""
    if key == "other":
        return {
            "death": "no", "title_tr": "Ölüm süreci izi yok, hal belirsiz",
            "title_en": "No dying pattern; the state is unclear",
            "text_tr": "Beyin etkinliği sürüyor, ama iz tek bir hale oturmuyor." + also_tr,
            "text_en": "Brain activity continues, but the trace fits no single state." + also_en,
        }
    return {
        "death": "no", "title_tr": f"Ölüm süreci izi yok. Bulunan hal: {label['tr']}",
        "title_en": f"No dying pattern. State found: {label['en']}",
        "text_tr": "Beyin etkinliği kaydın sonuna kadar sürüyor." + also_tr,
        "text_en": "Brain activity continues to the end of the recording." + also_en,
    }


# --------------------------------------------------- the two lists of ten


def _both(tr: str, en: str | None = None) -> dict[str, str]:
    return {"value": tr, "value_tr": tr, "value_en": en or tr}


def _pc(v: float) -> dict[str, str]:
    return _both(f"%{100 * v:.0f}", f"{100 * v:.0f}%")


def _medical_items(f: dict[str, float], key: str, info: dict[str, Any],
                   seal: dict[str, Any], seed: int = 0) -> list[dict[str, Any]]:
    """Ten measured findings, each with its usual range and a plain meaning."""
    items: list[dict[str, Any]] = []

    def add(title: tuple[str, str], value: dict[str, str], text: tuple[str, str],
            status: str = "info") -> None:
        items.append({"id": len(items) + 1, "title_tr": title[0], "title_en": title[1], **value,
                      "text_tr": text[0], "text_en": text[1], "status": status})

    add(("Kayıt özeti", "Recording summary"),
        _both(clock(info["total_s"], "tr"), clock(info["total_s"], "en")),
        (f"{info['channels']} EEG kanalı, saniyede {info['fs']:.0f} ölçüm. "
         f"Kaydın %{100 * info['coverage']:.0f} kadarı tarandı.",
         f"{info['channels']} EEG channels, {info['fs']:.0f} measurements per second. "
         f"{100 * info['coverage']:.0f}% of the recording was scanned."))

    uv = f["rms_uv"]
    add(("Dalga gücü", "Wave strength"), _both(f"{uv:.1f} µV"),
        (("Neredeyse ölçülemeyecek kadar zayıf.", "Almost too weak to measure.") if uv < 2 else
         ("Düşük gerilim. REM uykusunda ve bazı uyanık kişilerde de olağandır.",
          "Low voltage. Also ordinary in REM sleep and in some awake people.") if uv < 10 else
         ("Yetişkin saçlı derisinde beklenen aralıkta (yaklaşık 10-50 µV).",
          "Within the range expected on an adult scalp (about 10-50 µV).") if uv <= 50 else
         ("Beklenenden güçlü. Derin uyku, nöbet, çocuk kaydı ya da hareket buna yol açabilir.",
          "Stronger than usual. Deep sleep, a seizure, a child's EEG or movement can cause this.")),
        "bad" if uv < 2 else "warn" if uv > 50 else "good")

    a = f["alpha_peak"]
    add(("Alfa ritmi (8-13 Hz)", "Alpha rhythm (8-13 Hz)"), _pc(f["alpha"]),
        ("Belirgin bir alfa tepesi var. Gözler kapalı, sakin uyanıklıkta en güçlü halini alır.",
         "There is a clear alpha peak. It is strongest in calm wakefulness with closed eyes.")
        if a > 0.8 else
        ("Alfa tepesi zayıf. Gözler açıkken ve uykuda alfanın çekilmesi beklenir.",
         "The alpha peak is faint. Alpha is expected to retreat with open eyes and in sleep."))

    slow = f["delta"] + f["theta"]
    add(("Yavaş dalgaların payı", "Share of slow waves"), _pc(slow),
        ("Yavaş dalgalar baskın. Uykuda olağandır; uyanık bir yetişkinde açıklama ister.",
         "Slow waves dominate. Ordinary in sleep; in an awake adult they need explaining.")
        if slow > 0.75 else
        ("Yavaş ve hızlı dalgalar dengeli duruyor.", "Slow and fast waves are in balance."),
        "warn" if slow > 0.75 and key not in {"sleep", "dream"} else "good")

    sl = f["slope"]
    add(("Uyanıklık eğimi (1/f)", "Wakefulness slope (1/f)"), _both(f"{sl:.1f}"),
        ("Arka plan yatık. Uyanık beyinde beklenen tablo budur.",
         "The background is flat, as expected in an awake brain.") if sl > -1.9 else
        ("Arka plan orta diklikte. Rüyalı uykuda ve uykuya dalarken görülür.",
         "The background is moderately steep, as in dreaming and in falling asleep.")
        if sl > -2.6 else
        ("Arka plan dik. Rüyasız uykuda ve anestezide görülür.",
         "The background is steep, as in dreamless sleep and under anaesthesia."))

    q = f["suppressed"]
    add(("Sessiz bölümler (10 µV altı)", "Silent parts (under 10 µV)"), _pc(q),
        ("Sessizlik ölçülmedi. Beyin etkinliği kesintisiz.",
         "No silence was measured. Brain activity is continuous.") if q < 0.05 else
        ("Kısa sessizlikler var. Düşük gerilimli ya da baskılanmış bir kaydı düşündürür.",
         "There are short silences, suggesting low voltage or suppression.") if q < 0.4 else
        ("Kaydın büyük bölümü sessiz. Gerçek bir hastada acil uzman değerlendirmesi gerekir.",
         "Much of the recording is silent. In a real patient this needs urgent expert review."),
        "good" if q < 0.05 else "warn" if q < 0.4 else "bad")

    prof = PROFILES[key]
    end = f["trailing_silence"]
    fades = key == "terminal"
    add(("Sönme ve kalp bağlamı", "Fading and the heart"),
        _both(f"sonda %{100 * end:.0f} sessizlik", f"{100 * end:.0f}% silent at the end"),
        (("Dalgalar geri gelmeyen bir sessizliğe iniyor. " if fades else
          "Geri dönüşsüz bir sönme görülmüyor. ") + prof["cardio_tr"],
         ("The waves sink into a silence that does not lift. " if fades else
          "No irreversible fading is seen. ") + prof["cardio_en"]),
        "bad" if fades else "good")

    sp = f["spindles_per_min"]
    add(("Uyku iğcikleri", "Sleep spindles"), _both(f"{sp:.0f}/dk", f"{sp:.0f}/min"),
        ("Uykunun imzası sayılan kısa dalga paketleri seçiliyor.",
         "Short packets that count as the signature of sleep can be made out.")
        if sp >= 2 and f["sigma_peak"] > 0.35 and key in {"sleep", "other"} else
        ("Belirgin iğcik yok. Uyanıklıkta ve rüyalı uykuda beklenen durumdur.",
         "No clear spindles, as expected in waking and in dreaming sleep."))

    fit = key == "epilepsy"
    add(("Nöbet benzeri tekrar", "Seizure-like repetition"), _pc(f["rhythmicity"]),
        ("Güçlü dalga kendini saniyede birkaç kez aynen yineliyor. Çiğneme ve titreme de bunu "
         "yapabilir; kesin yorum uzmanındır.",
         "A strong wave repeats itself several times a second. Chewing and tremor can do this "
         "too; an expert must decide.") if fit else
        ("Nöbeti düşündüren güçlü ve tekdüze bir yineleme ölçülmedi. Bu, epilepsiyi dışlamaz.",
         "No strong, uniform repetition suggesting a seizure was measured. This does not rule "
         "out epilepsy."), "bad" if fit else "good")

    notes_tr, notes_en = [], []
    if info["unit"] == "normalized":
        notes_tr.append("Dosyada gerçek gerilim yok; genliğe dayanan yorumlar zayıf.")
        notes_en.append("The file holds no true voltage, so amplitude readings are weak.")
    if info["channels"] < 2:
        notes_tr.append("Tek kanal var; bölgeler karşılaştırılamaz.")
        notes_en.append("Only one channel, so regions cannot be compared.")
    if info["total_s"] < 30:
        notes_tr.append("Kayıt 30 saniyeden kısa.")
        notes_en.append("The recording is shorter than 30 seconds.")
    if "picture" in info["notes"]:
        notes_tr.append("Değerler bir resimden yaklaşık okundu; süre tahminidir.")
        notes_en.append("Values were read approximately from a picture; time is estimated.")
    if "epochs" in info["notes"]:
        notes_tr.append("Kayıt bölümlere ayrılmış; aralardaki süre dosyada yok.")
        notes_en.append("The recording was cut into epochs; the time between them is missing.")
    if "truncated" in info["notes"] or "skipped" in info["notes"]:
        notes_tr.append("Dosyanın bir bölümü eksik ya da okunamadı.")
        notes_en.append("Part of the file is missing or could not be read.")
    sure = info["confidence"]
    add(("Sonuca güven", "Confidence in the result"), _pc(sure),
        (" ".join(notes_tr) or "Süre, kanal sayısı ve birim yeterli görünüyor.",
         " ".join(notes_en) or "Length, channels and units look sufficient."),
        "warn" if notes_tr or sure < 0.5 else "good")

    # A measured sentence from this very recording for the items it concerns.
    pace, soil = portrait.rhythm(seal), portrait.moments(seal)
    own = {
        1: pace, 2: soil,
        4: (f"Delta %{100 * f['delta']:.0f}, teta %{100 * f['theta']:.0f}.",
            f"Delta {100 * f['delta']:.0f}%, theta {100 * f['theta']:.0f}%."),
        3: (f"Alfa tepesi çevresinden {10 ** f['alpha_peak']:.1f} kat güçlü.",
            f"The alpha peak stands {10 ** f['alpha_peak']:.1f} times above its surroundings."),
        5: (f"Tam değer {sl:.2f}.", f"The exact value is {sl:.2f}."),
        6: (f"Ortalama dalga gücü {uv:.1f} µV iken sessiz oran %{100 * q:.1f}.",
            f"With an average strength of {uv:.1f} µV, the silent share is {100 * q:.1f}%."),
        8: (f"İğcik bandındaki tepe {10 ** f['sigma_peak']:.2f} kat.",
            f"The peak in the spindle band is {10 ** f['sigma_peak']:.2f} times."),
        9: (f"En belirgin ritim saniyede {f['peak_hz']:.1f} dalga, yineleme %{100 * f['rhythmicity']:.1f}.",
            f"The clearest rhythm runs at {f['peak_hz']:.1f} Hz and repeats by {100 * f['rhythmicity']:.1f}%."),
        7: portrait.silence(seal, info["total_s"]) if fades else ("", ""),
        10: ("Kanıt güçlü." if sure >= 0.65 else "Kanıt orta düzeyde." if sure >= 0.4 else
             "Kanıt zayıf; sonucu bir olasılık olarak oku.",
             "The evidence is strong." if sure >= 0.65 else "The evidence is moderate."
             if sure >= 0.4 else "The evidence is weak; read the result as one possibility."),
    }
    for item in items:
        extra = own.get(item["id"], ("", ""))
        fact = journeys.pick(seed, f"m{item['id']}", journeys.MED_POOL[item["id"]])
        item["text_tr"] = " ".join(f"{item['text_tr']} {extra[0]} {fact[0]}".split())
        item["text_en"] = " ".join(f"{item['text_en']} {extra[1]} {fact[1]}".split())
    return items


def _readings(key: str, death: str, idx: float, collapse: float, plv: float, lzc: float,
              ent: float, conf: float, seal: dict[str, Any], seed: int = 0) -> list[dict[str, Any]]:
    """Ten interpretive scores; each names the measurement it rests on."""
    dying = key == "terminal"
    slow, theta = seal["slow"], float(seal["features"]["theta"])
    # How far each state usually takes the sense of time and the outside world away;
    # the slow waves of this recording then shift the score.
    drift = {"terminal": 0.75, "dream": 0.85, "sleep": 0.7, "anesthesia": 0.9, "epilepsy": 0.6,
             "meditation": 0.5, "normal": 0.1}.get(key, 0.35)
    away = {"terminal": 0.9, "sleep": 0.85, "dream": 0.8, "anesthesia": 0.95, "epilepsy": 0.6,
            "meditation": 0.35, "normal": 0.05}.get(key, 0.3)
    c, s = f"%{100 * plv:.1f}", f"%{100 * collapse:.1f}"
    raw: list[tuple[str, str, float, str, str, str, str]] = [
        ("İç deneyimin sürme ihtimali", "Chance that inner experience continues", idx,
         "Düzenli sinyal, iç deneyim için gereken zeminin korunduğunu düşündürür.",
         "An ordered signal suggests the ground for inner experience is preserved.",
         f"korunan yapı %{100 * idx:.1f}", f"preserved structure {100 * idx:.1f}%"),
        ("Bilinçli farkındalık penceresi", "Window of conscious awareness",
         (0.6 * plv + 0.4 * lzc) * (1 - collapse),
         "Bölgeler birlikte çalışıp sinyal zengin kaldıkça farkındalık daha olasıdır.",
         "Awareness is likelier while regions work together and the signal stays rich.",
         f"bölgelerin uyumu {c}", f"regions in step {c[1:]}%"),
        ("Bilinçaltı işlem", "Unconscious processing", (0.4 * (1 - ent) + 0.6 * lzc) * (1 - collapse),
         "Beyin, dışarıya hiçbir şey göstermeden de sesleri ve anıları işleyebilir.",
         "A brain can process sounds and memories without showing anything outside.",
         f"karmaşıklık {lzc:.3f}", f"complexity {lzc:.3f}"),
        ("Hayatın film şeridi gibi geçmesi", "Life passing before the eyes",
         0.4 * conf + 0.3 * plv if dying else 0.25 + 0.3 * plv + 0.4 * theta,
         "Ölümden dönenlerin bir bölümü bunu anlatır. Birkaç hastada son anlarda gama artışı "
         "bildirildi; ikisi arasındaki bağ kanıtlanmadı.",
         "Some people who came close to death describe this. A late gamma rise was reported in a "
         "few patients; a link between the two is unproven.",
         f"bölgelerin uyumu {c}, teta payı %{100 * theta:.0f}",
         f"regions in step {c[1:]}%, theta {100 * theta:.0f}%"),
        ("Duygusal dinginlik", "Emotional calm", idx * (1 - abs(ent - 0.45)),
         "Düzenli ritimler sakinlikle bağdaşır. Duygunun kendisi EEG'den okunamaz.",
         "Regular rhythms fit with calm. The feeling itself cannot be read from EEG.",
         f"entropi {ent:.3f}", f"entropy {ent:.3f}"),
        ("Zaman algısının değişmesi", "Altered sense of time", 0.8 * drift + 0.2 * slow,
         "Uyku, rüya ve eşik hallerinde zaman uzar, kısalır ya da kaybolur.",
         "In sleep, dreams and threshold states time stretches, shrinks or disappears.",
         f"tanınan hal, yavaş dalgalar %{100 * slow:.0f}",
         f"the recognised state, slow waves {100 * slow:.0f}%"),
        ("Dış dünyadan kopuş", "Detachment from the outside world",
         max(collapse, 0.8 * away + 0.2 * slow),
         "Bulunan hal, dış sesin ve ışığın içeri ne kadar az girdiğini belirler.",
         "The state found sets how little sound and light gets in from outside.",
         f"tanınan hal, sönüm {s}", f"the recognised state, fading {s[1:]}%"),
        ("Eşikten geçiş", "Crossing the threshold", conf if dying else 0.05,
         "Kayıt, etkinlikten sessizliğe tek yönlü bir geçişe benziyor.",
         "The recording resembles a one-way passage from activity into silence.",
         f"sönüm {s}", f"fading {s[1:]}%"),
        ("Ölçümün sınırı", "The limit of measurement", collapse if dying else 0.1 + 0.3 * (1 - conf),
         "Saçlı deri elektrotları derin yapıları duymaz. Skor, göremediğimiz bölümün büyüklüğünü "
         "anlatır.",
         "Scalp electrodes do not hear deep structures. The score stands for how much we cannot "
         "see.", f"sönüm {s}", f"fading {s[1:]}%"),
        ("Genel afterlife yorumu", "Overall afterlife view",
         0.5 * conf + 0.3 * idx if dying else 0.0,
         "Skor, ölüm eşiği anlatılarına benzerliği özetler. Ölümden sonra bir yaşamı kanıtlamaz "
         "ya da çürütmez.",
         "The score sums up the resemblance to accounts from the threshold of death. It neither "
         "proves nor disproves a life after death.", "tüm ölçümler", "all measurements"),
    ]
    swapped = fit_readings(
        [{"id": i + 1, "title_tr": r[0], "title_en": r[1], "score": r[2], "text_tr": r[3],
          "text_en": r[4]} for i, r in enumerate(raw)], key)
    pictures = journeys.shuffled(seed, "pictures", journeys.comparisons(seal, lzc))
    for item, r in zip(swapped, raw, strict=True):
        if item["id"] in journeys.READ_POOL:
            opening = journeys.pick(seed, f"r{item['id']}", (
                (item["text_tr"], item["text_en"]), *journeys.READ_POOL[item["id"]]))
            item["text_tr"], item["text_en"] = opening
        if pictures and item["id"] not in (1, 3, 5):
            own = pictures.pop()
            item["text_tr"] += f" {own[0]}"
            item["text_en"] += f" {own[1]}"
        if not dying and item["id"] in (8, 10):
            # The swapped title speaks about the found state, so its score must too.
            item["score"] = conf if item["id"] == 10 else 0.5 * conf + 0.3 * idx
        item["score"] = round(float(np.clip(item["score"], 0.0, 0.97)), 3)
        grounds = (r[5], r[6])
        if not dying and item["id"] in (8, 10):
            grounds = (f"sinyalin bu hale benzerliği %{100 * conf:.0f}",
                       f"resemblance of the signal to this state {100 * conf:.0f}%")
        tone = portrait.level(item["id"], item["score"])
        item["text_tr"] += f" {tone[0]} Dayanak: {grounds[0]}."
        item["text_en"] += f" {tone[1]} Based on: {grounds[1]}."
    if death == "no":
        swapped[0]["text_tr"] = "Ölüm süreci izi bulunmadı. " + swapped[0]["text_tr"]
        swapped[0]["text_en"] = "No dying pattern was found. " + swapped[0]["text_en"]
    return swapped


# ---------------------------------------------------------------- the report


def analyse_recording(
    rec: Recording, filename: str, title: str = "", category: str = "auto",
    reconstruct: Callable[[np.ndarray], list[float] | None] | None = None,
    context: str | None = None,
) -> dict[str, Any]:
    """Scan a whole recording and return the JSON-ready report.

    Args:
        rec: Opened recording.
        filename: Original file name, shown to the user.
        title: Optional display title.
        category: ``"auto"`` or a scenario chosen by the user.
        reconstruct: Optional denoiser for the first channel.
        context: Known situation of a synthetic example; it shapes the words, not the finding.

    Raises:
        RecordingError: When the recording cannot be analysed.
    """
    if category != "auto" and category not in PROFILES:
        raise RecordingError("Bilinmeyen kayıt türü.")
    reader = _Reader(rec)
    seen = _survey(reader)
    result = seen["result"]
    clean_title = (title or "").strip()[:200] or Path(filename).stem[:200] or "EEG"
    cat = _name_state(seen["key"], clean_title, filename, category)
    key = cat["key"]
    start, length = seen["focus"]
    data = reader.read(start, length)
    fs = reader.fs
    marks = result["features"]
    if result["unit"] != "empty":
        result["unit"] = reader.unit
    if key != result["key"] or key != seen["key"]:
        result["evidence"] = evidence_for(key, marks)

    abrupt = key == "terminal" and _stops_abruptly(data, fs)
    verdict = _verdict(key, cat["source"], result, abrupt, seen["found"])

    # Complexity and synchrony, on ten seconds of living signal.
    take = int(min(10.0, data.shape[1] / fs) * fs)
    offset = 0 if key == "terminal" else (data.shape[1] - take) // 2
    pair = data[: min(8, len(data)), offset: offset + take]
    pipe_fs = fs
    if fs <= 110:  # the 50 Hz notch of the pipeline needs a higher rate
        pair, pipe_fs = resample_poly(pair, 5, 2, axis=-1), fs * 2.5
    frame = ProcessingPipeline(ProcessingConfig(fs=pipe_fs)).run(
        np.vstack([pair, pair]) if len(pair) == 1 else pair)
    plv = float(frame.phase_locking_value) if len(pair) > 1 else 0.0
    ent, lzc = float(frame.spectral_entropy), float(frame.lempel_ziv_complexity)

    # Fading: silence, plus the voltage lost on the way into it.
    lost = 1 - 10 ** -max(0.0, marks["decay"]) if key == "terminal" else 0.0
    collapse = float(np.clip(max(marks["suppressed"], lost), 0.0, 1.0))
    peaks = max(marks["alpha_peak"], marks["sigma_peak"], marks["theta_peak"])
    order = 0.45 + 0.35 * float(np.clip(peaks, 0, 1)) + 0.2 * plv
    index = round(float(np.clip(order * (1 - 0.85 * collapse), 0.0, 0.97)), 4)
    if result["unit"] == "empty":
        index = 0.0
    conf = float(result["scores"].get(key, 0.0)) if key != "other" else 0.0
    if rec.source == "picture":
        conf = min(conf, 0.35)  # traced lines never carry strong evidence
        verdict = _picture_verdict(key)
    phase = "NORMAL" if key != "terminal" else (
        "ISOELECTRIC_FLATLINE" if marks["suppressed"] > 0.9 else "HYPOXIA")

    info = {"total_s": rec.duration_s, "channels": len(reader.names), "fs": rec.fs,
            "coverage": seen["coverage"], "unit": result["unit"], "confidence": conf,
            "notes": rec.notes}
    seal = portrait.measure(data, fs, start, marks)
    seed = journeys.fingerprint(data)
    if category != "auto":
        context = None  # the user asked for the reading of another state
    names = {k: (v["tr"], v["en"]) for k, v in PROFILES.items()}
    expert = build_expert(key) | (journeys.expert_for(context) if context else {})
    view = portrait.impression(key, names[key], cat["source"] == "manual", conf, seal,
                               rec.duration_s)
    pace = portrait.rhythm(seal)
    for n, lang in enumerate(("tr", "en")):
        expert[f"plain_{lang}"] = f"{view[n]} {expert[f'plain_{lang}']}"
        expert[f"neuro_{lang}"] = f"{pace[n]} {expert[f'neuro_{lang}']}"
    readings = _readings(key, verdict["death"], index, collapse, plv, lzc, ent, conf, seal, seed)
    states = [x["key"] for x in seen["timeline"]]
    changes = sum(a != b for a, b in pairwise(states))
    step = max(1, data.shape[1] // 1400)
    preview = data[0]
    others = data[1:8, ::max(1, data.shape[1] // 700)]
    scenario = {**result, "key": seen["key"], "timeline": seen["timeline"],
                "found": seen["found"], "coverage": seen["coverage"]}
    return {
        "ok": True, "filename": filename, "title": clean_title, "category": cat,
        "source": rec.source,
        "scenario": scenario, "verdict": verdict, "expert": expert,
        "window": {"start_s": round(start, 2), "total_s": round(rec.duration_s, 2)},
        "fs": rec.fs, "n_channels": len(reader.names), "n_samples": int(data.shape[1]),
        "duration_s": round(data.shape[1] / fs, 3), "channel_names": reader.names,
        "preview_channel": [round(float(v), 3) for v in preview[::step]],
        "preview_others": [[round(float(v), 1) for v in row] for row in others],
        "reconstructed_preview": reconstruct(preview) if reconstruct else None,
        "metrics": {
            "spectral_entropy": ent, "lempel_ziv_complexity": lzc, "phase_locking_value": plv,
            "alpha_gamma_ratio": float(frame.alpha_gamma_ratio), "collapse_index": collapse,
            "phase": phase, "band_powers": {k: float(v) for k, v in frame.band_powers.items()},
        },
        "prediction": {
            "predicted_phase": phase, "consciousness_index": index, "confidence": round(conf, 4),
            "interpretation": expert["plain_tr"], "interpretation_tr": expert["plain_tr"],
            "interpretation_en": expert["plain_en"],
            "model_type": "Rule-based EEG scenario recognition (research/demo)",
            "disclaimer": RESEARCH_NOTICE,
        },
        "analysis_items": _medical_items(marks, key, info, seal, seed),
        "afterlife_predictions": readings,
        "quantum_predictions": journeys.quantum_readings(
            seed, seal, plv, lzc, ent, collapse, changes),
        "context": {"key": context, "label_tr": journeys.SPECIAL_STORIES[context]["label"][0],
                    "label_en": journeys.SPECIAL_STORIES[context]["label"][1]} if context else None,
        "story": {"scenes": build_story(key, verdict, result["evidence"], plv, seen, readings,
                                        names, rec.duration_s, seal, conf, seed, context),
                  "style": journeys.style(key, context, seed)},
        "notice": RESEARCH_NOTICE,
    }


def analyse_sample(scenario: str, category: str = "auto", seed: int = 7) -> dict[str, Any]:
    """Run a synthetic example through the same path as an uploaded file.

    Every ``seed`` is another recording of the same situation.
    """
    if scenario not in SCENARIOS + SPECIAL:
        raise KeyError(scenario)
    data = make_sample(scenario, seed=seed)
    rec = Recording([f"CH{i + 1}" for i in range(len(data))], 250.0, data.shape[1],
                    lambda a, n: data[:, a: a + n], known_unit=True)
    # A neutral name: the scenario must be recognised from the signal.
    return analyse_recording(rec, "sentetik.csv", "Sentetik örnek", category,
                             context=scenario if scenario in SPECIAL else None)
