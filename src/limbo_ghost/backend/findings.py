"""Thirty different measurements of one recording, each put into words.

Every place in the three lists of ten has a measurement of its own, so no two
items say the same thing, and what an item says follows from its number.
"""

from __future__ import annotations

import zlib
from itertools import combinations
from typing import Any

import numpy as np
from scipy import signal

from limbo_ghost.backend.portrait import stamp

Pair = tuple[str, str]
BANDS: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
NAMES: dict[str, Pair] = {
    "delta": ("delta", "delta"), "theta": ("teta", "theta"), "alpha": ("alfa", "alpha"),
    "beta": ("beta", "beta"), "gamma": ("gama", "gamma")}
WINDOW_S = 2.0


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return ``(first, end)`` of every stretch of true values."""
    edge = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
    return list(zip(edge[::2].tolist(), edge[1::2].tolist(), strict=True))


def _band(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    hi = min(hi, 0.45 * fs)
    if lo >= hi:
        return np.zeros_like(x)
    return signal.sosfiltfilt(signal.butter(2, (lo, hi), "bandpass", fs=fs, output="sos"), x,
                              axis=-1, padlen=min(x.shape[-1] - 1, int(fs)))


def _slope(f: np.ndarray, p: np.ndarray) -> float:
    use = (f >= 2) & (f <= 40) & ~((f >= 7) & (f <= 14)) & (p > 0)
    return float(np.polyfit(np.log10(f[use]), np.log10(p[use]), 1)[0]) if use.sum() > 4 else 0.0


def _packed(x: np.ndarray) -> float:
    """Share of the signal that is left after lossless packing: low means repetitive."""
    sd = float(np.std(x)) or 1.0
    raw = np.clip(np.round(x / sd * 12), -127, 127).astype(np.int8).tobytes()
    return min(1.0, len(zlib.compress(raw, 9)) / max(1, len(raw)))


def study(data: np.ndarray, fs: float, start: float, names: list[str]) -> dict[str, Any] | None:
    """Measure one section; ``None`` when there is too little living signal."""
    x = np.asarray(data, dtype=float)
    size = int(WINDOW_S * fs)
    n = x.shape[1] // size
    if n < 3 or fs < 60 or float(np.std(x)) < 0.05:
        return None
    x = x[:16, : n * size]
    x = x - x.mean(axis=-1, keepdims=True)
    names = [str(v)[:14] for v in names[: len(x)]]
    cut = x.reshape(len(x), n, size)
    f = np.fft.rfftfreq(size, 1 / fs)
    power = np.abs(np.fft.rfft((cut - cut.mean(-1, keepdims=True)) * np.hanning(size), axis=-1)) ** 2
    wide = (f >= 0.5) & (f < 45)
    whole = power[..., wide].sum(-1) + 1e-12
    share = {k: power[..., (f >= a) & (f < b)].sum(-1) / whole for k, (a, b) in BANDS.items()}
    raw = {k: np.median(power[..., (f >= a) & (f < b)].sum(-1), axis=0) for k, (a, b) in BANDS.items()}
    rms = np.std(cut, axis=-1)
    level = np.median(rms, axis=0)
    mean = share.copy()
    spectrum = power.mean(axis=(0, 1))
    third = max(1, n // 3)
    lead = int(np.argmax(rms.mean(1)))
    one = x[lead]
    at = lambda i: stamp(start + i * WINDOW_S)  # noqa: E731
    d: dict[str, Any] = {"n": n, "names": names, "start": start, "at": at, "level": level,
                         "seconds": n * WINDOW_S, "chan": rms.mean(1), "lead": lead,
                         "share": {k: v.mean() for k, v in mean.items()}}
    d["parts"] = (float(level[:third].mean()), float(level[-third:].mean()))
    # alpha: where its peak stands, and how often it steps back
    near = (f >= 7) & (f <= 13.5)
    tilt = spectrum * np.maximum(f, 0.5) ** 1.5
    d["alpha_hz"] = float(f[near][np.argmax(tilt[near])])
    d["alpha_chan"] = int(np.argmax(share["alpha"].mean(1)))
    low = raw["alpha"] < 0.5 * np.median(raw["alpha"])
    gaps = _runs(low)
    d["alpha_gaps"] = (len(gaps), max((b - a for a, b in gaps), default=0) * WINDOW_S,
                       at(max(gaps, key=lambda g: g[1] - g[0])[0]) if gaps else "")
    slow = (share["delta"] + share["theta"]).mean(1)
    d["slow_chan"] = (int(np.argmax(slow)), int(np.argmin(slow)), float(slow.max()), float(slow.min()))
    halves = [power[:, a].mean(axis=(0, 1)) for a in (slice(None, n // 2), slice(n - n // 2, None))]
    d["slopes"] = tuple(_slope(f, h) for h in halves)
    # one-second loudness, for silences, dips and the ending
    sec = max(1, int(fs))
    loud = np.median(np.std(x[:, : x.shape[1] // sec * sec].reshape(len(x), -1, sec), axis=-1), axis=0)
    mid = float(np.median(loud)) or 1e-9
    d["loud"], d["mid"] = loud, mid
    d["silent"] = [(a, b - a) for a, b in _runs(loud < 4)]
    d["dips"] = [(a, b) for a, b in _runs(loud < 0.6 * mid)]
    jump = np.abs(np.diff(loud))
    d["jump"] = (int(np.argmax(jump)) + 1, float(loud[np.argmax(jump)]), float(loud[np.argmax(jump) + 1]))
    d["sway"] = float(np.std(loud) / max(float(np.mean(loud)), 1e-9))
    # fast packets in the spindle band and theta packets
    for key, (lo, hi), limit in (("sigma", (11, 16), 0.4), ("theta_run", (4, 8), 0.6), ("fast", (30, 45), 0.15)):
        env = np.abs(signal.hilbert(_band(one, fs, lo, hi)))
        env = np.convolve(env, np.ones(max(1, int(0.2 * fs))) / max(1, int(0.2 * fs)), "same")
        base = float(np.median(env)) or 1e-9
        hits = [(a, b) for a, b in _runs(env > 2 * base) if (b - a) / fs >= limit]
        top = int(np.argmax(env))
        d[key] = {"count": len(hits), "at": stamp(start + top / fs), "times": float(env[top] / base),
                  "long": max(((b - a) / fs for a, b in hits), default=0.0), "uv": float(env[top])}
    # repetition: for each window, how well the wave matches itself one period later
    same, pace = [], []
    for w in cut[lead]:
        y = signal.lfilter(np.ones(5) / 5, 1, w - w.mean())
        ac = np.correlate(y, y, "full")[size - 1:] / max(float(y @ y), 1e-9)
        a, b = int(fs / 12), min(int(fs / 1.5), size - 1)
        k = a + int(np.argmax(ac[a:b]))
        same.append(float(ac[k] * size / (size - k)))
        pace.append(fs / k)
    long = max(_runs(np.array(same) > 0.6), key=lambda r: r[1] - r[0], default=(0, 0))
    d["repeat"] = (long, float(np.max(same)), pace[long[0]], pace[max(long[0], long[1] - 1)], int(np.argmax(same)))
    # centre of gravity of the spectrum: the pace of the inner clock
    heart = (power[..., wide] * f[wide]).sum(-1).mean(0) / whole.mean(0)
    d["clock"] = (float(heart.min()), float(heart.max()), at(int(np.argmin(heart))), at(int(np.argmax(heart))))
    slowed = (share["delta"] + share["theta"]).mean(0) > 0.6
    d["slowed"] = (float(slowed.mean()), max((b - a for a, b in _runs(slowed)), default=0) * WINDOW_S)
    # the moment at which the make-up of the signal changes most
    table = np.stack([share[k].mean(0) for k in BANDS])
    w = max(1, min(4, n // 3))
    steps = [np.abs(table[:, i: i + w].mean(1) - table[:, i - w: i].mean(1)) for i in range(w, n - w + 1)]
    i = int(np.argmax([v.sum() for v in steps]))
    j = int(np.argmax(steps[i]))
    d["turn"] = (at(i + w), list(BANDS)[j], float(table[j, i: i + w].mean()), float(table[j, i + w: i + 2 * w].mean()))
    d["packed"] = (_packed(one), _packed(one[: one.size // 2]), _packed(one[one.size // 2:]))
    # theta phase against fast amplitude, compared with shuffled time
    phase = np.angle(signal.hilbert(_band(one, fs, 4, 8)))
    env = np.abs(signal.hilbert(_band(one, fs, 30, 45)))
    tie = lambda e: float(np.abs(np.mean(e * np.exp(1j * phase))) / max(float(e.mean()), 1e-9))  # noqa: E731
    chance = np.mean([tie(np.roll(env, int(env.size * k / 21))) for k in range(1, 21)])
    d["tie"] = float(tie(env) / max(chance, 1e-9))
    # how long the leading rhythm keeps its beat
    top = float(np.clip(f[wide][np.argmax((spectrum * np.maximum(f, 0.5))[wide])], 2, 30))
    wave = signal.hilbert(_band(one, fs, max(0.5, top - 1.5), top + 1.5))
    lags = np.arange(1, min(one.size // 2, int(8 * fs)), max(1, int(fs / 25)))
    keep = [abs(np.vdot(wave[:-k], wave[k:])) / max(float(np.vdot(wave, wave).real), 1e-9) for k in lags]
    d["beat"] = (top, float(lags[next((i for i, v in enumerate(keep) if v < 0.37), len(keep) - 1)] / fs))
    calm = np.abs(level / np.maximum(np.median(level), 1e-9) - 1) < 0.2
    hold = max(_runs(calm), key=lambda r: r[1] - r[0], default=(0, 0))
    d["hold"] = (at(hold[0]), (hold[1] - hold[0]) * WINDOW_S)
    # regions: agreement, delay, and how much of one is contained in the others
    d["pairs"] = None
    if len(x) > 1:
        c = np.corrcoef(x + 1e-9 * np.random.default_rng(0).standard_normal(x.shape))
        pairs = sorted(combinations(range(len(x)), 2), key=lambda p: c[p])
        a, b = pairs[-1]
        d["pairs"] = (pairs[-1], float(c[pairs[-1]]), pairs[0], float(c[pairs[0]]))
        first, last = x[0], x[-1]
        reach = int(0.1 * fs)
        cc = [float(np.vdot(first[reach + k: first.size - reach + k], last[reach: last.size - reach])) for k in range(-reach, reach + 1)]
        d["delay"] = (int(np.argmax(np.abs(cc))) - reach) * 1000 / fs
        rebuilt = []
        for k in range(len(x)):
            rest = np.delete(x, k, 0).T
            fit = rest @ np.linalg.lstsq(rest, x[k], rcond=None)[0]
            rebuilt.append(1 - float(np.var(x[k] - fit)) / max(float(np.var(x[k])), 1e-9))
        d["rebuilt"] = (int(np.argmin(rebuilt)), float(np.clip(min(rebuilt), 0, 1)))
    return d


def scores(d: dict[str, Any], old: list[float]) -> list[float]:
    """Let the scores of the readings follow the same findings as their words."""
    out = list(old)
    if d["pairs"] and d["pairs"][3] > 0.9:
        out[1] *= 0.6  # one common wave is not a wide awareness
    out[2] = 0.08 + 0.8 * float(np.clip((d["tie"] - 1) / 3, 0, 1))
    out[3] = 0.5 * old[3] + 0.4 * min(1.0, d["theta_run"]["count"] / 5)
    out[4] = 0.95 * float(np.clip(1 - 1.2 * d["sway"], 0.03, 1))
    out[5] = 0.5 * old[5] + 0.45 * float(np.clip((d["clock"][1] / max(d["clock"][0], 1e-9) - 1) / 4, 0, 1))
    out[6] = 0.6 * old[6] + 0.4 * d["slowed"][0]
    return out


def _p(v: float) -> str:
    return f"{100 * v:.0f}"


# ------------------------------------------------------------- medical list


def medical(d: dict[str, Any], item: int, key: str) -> Pair:
    """What this recording itself shows for a medical item."""
    names, at = d["names"], d["at"]
    if item == 1:
        if len(names) < 2:
            return (f"Tek kanal ({names[0]}) ortalama {d['chan'][0]:.1f} µV ile kaydedilmiş; sağ-sol karşılaştırması yapılamıyor.",
                    f"The single channel ({names[0]}) averages {d['chan'][0]:.1f} µV; left and right cannot be compared.")
        a, b = d["lead"], int(np.argmin(d["chan"]))
        r = d["chan"][a] / max(d["chan"][b], 1e-9)
        end = (("Fark belirgin: elektrot teması ya da bölgesel bir neden araştırılmalı.", "The gap is marked: check electrode contact or a local cause.") if r > 2 else
               ("Kanallar birbirine yakın, tek bir elektrot tabloyu bozmuyor.", "The channels are close; no single electrode distorts the picture."))
        return (f"En güçlü kanal {names[a]} ({d['chan'][a]:.1f} µV), en zayıfı {names[b]} ({d['chan'][b]:.1f} µV): {r:.1f} kat fark. {end[0]}",
                f"The strongest channel is {names[a]} ({d['chan'][a]:.1f} µV), the weakest {names[b]} ({d['chan'][b]:.1f} µV): a factor of {r:.1f}. {end[1]}")
    if item == 2:
        a, b = d["parts"]
        ch = b / max(a, 1e-9) - 1
        top = int(np.argmax(d["loud"]))
        word = ((f"yüzde {_p(ch)} artıyor", f"rises by {_p(ch)} percent") if ch > 0.15 else
                (f"yüzde {_p(-ch)} azalıyor", f"falls by {_p(-ch)} percent") if ch < -0.15 else
                ("neredeyse değişmiyor", "hardly changes"))
        return (f"Güç baştan sona {word[0]} ({a:.1f} → {b:.1f} µV). Tepe {stamp(d['start'] + top)} saniyesinde: {d['loud'][top]:.0f} µV, ortancanın {d['loud'][top] / d['mid']:.1f} katı.",
                f"From beginning to end strength {word[1]} ({a:.1f} → {b:.1f} µV). It peaks at {stamp(d['start'] + top)}: {d['loud'][top]:.0f} µV, {d['loud'][top] / d['mid']:.1f} times the median.")
    if item == 3:
        k, long, when = d["alpha_gaps"]
        hz = d["alpha_hz"]
        kind = (("alt sınırın yakınında, yavaş bir alfa", "a slow alpha near the lower limit") if hz < 8.6 else ("hızlı bir alfa", "a fast alpha") if hz > 11 else ("yetişkinde sık görülen aralıkta", "in the range common in adults"))
        lapse = ((f"{k} kez yarıdan fazla çekiliyor; en uzunu {when} noktasında, yaklaşık {long:.0f} saniye.", f"It steps back by more than half {k} times, longest at {when} for about {long:.0f} seconds.") if k else
                 ("Kayıt boyunca hiç yarıya düşmüyor.", "It never drops to half during the recording."))
        return (f"Bu bandın en güçlü noktası {hz:.1f} Hz: {kind[0]}. En çok {names[d['alpha_chan']]} kanalında. {lapse[0]}",
                f"The strongest point of this band is {hz:.1f} Hz: {kind[1]}. It is largest in {names[d['alpha_chan']]}. {lapse[1]}")
    if item == 4:
        a, b, hi, lo = d["slow_chan"]
        if len(names) < 2:
            return ("Tek kanal olduğu için yavaşlamanın bölgesel olup olmadığı söylenemez.", "With one channel, whether the slowing is local cannot be told.")
        if hi - lo > 0.12:
            return (f"Yavaşlama eşit dağılmıyor: {names[a]} yüzde {_p(hi)}, {names[b]} yüzde {_p(lo)}. Tek tarafta kalıcı yavaşlama, o bölgeye bakmayı gerektirir.",
                    f"The slowing is uneven: {names[a]} {_p(hi)} percent, {names[b]} {_p(lo)} percent. Lasting slowing on one side calls for a look at that region.")
        return (f"Dağılım yaygın: kanallar arasında yalnızca {100 * (hi - lo):.0f} puan fark var, tek bir bölge öne çıkmıyor.",
                f"The spread is even: channels differ by only {100 * (hi - lo):.0f} points, and no region stands out.")
    if item == 5:
        a, b = d["slopes"]
        word = (("değişiyor, ama sönen bir sinyalde bu sayı uyanıklığı ölçmez", "changes, but in a fading signal this number does not measure arousal") if key == "terminal" else
                ("dikleşiyor: beyin uykululuğa ya da baskılanmaya doğru kayıyor", "steepens: the brain drifts towards drowsiness or suppression") if b < a - 0.2 else
                ("yatıklaşıyor: uyarılma artıyor", "flattens: arousal is rising") if b > a + 0.2 else
                ("sabit kalıyor: uyanıklık düzeyi değişmemiş", "holds steady: the level of arousal has not moved"))
        return (f"İlk yarıda {a:.2f}, ikinci yarıda {b:.2f}; eğim {word[0]}.", f"It is {a:.2f} in the first half and {b:.2f} in the second; the slope {word[1]}.")
    if item == 6:
        s = d["silent"]
        if s:
            t, long = max(s, key=lambda v: v[1])
            total = sum(v[1] for v in s)
            return (f"4 µV altına {len(s)} kez iniyor, toplam {total} saniye. En uzunu {stamp(d['start'] + t)} noktasında başlıyor ve {long} saniye sürüyor.",
                    f"It falls under 4 µV {len(s)} times, {total} seconds in all. The longest starts at {stamp(d['start'] + t)} and lasts {long} seconds.")
        i = int(np.argmin(d["loud"]))
        return (f"En sessiz saniye {stamp(d['start'] + i)}: orada bile {d['loud'][i]:.1f} µV var.", f"The quietest second is {stamp(d['start'] + i)}: even there {d['loud'][i]:.1f} µV remain.")
    if item == 7:
        left = float(np.mean(d["loud"][-3:]) / max(float(np.percentile(d["loud"], 80)), 1e-9))
        if key == "terminal" and left < 0.3:
            top = float(np.percentile(d["loud"], 80))
            half, gone = (int(np.flatnonzero(d["loud"] > q * top)[-1]) + 1 for q in (0.5, 0.15))
            return (f"Gerilim {stamp(d['start'] + half)} noktasında yarıya iniyor, {max(0, gone - half)} saniye sonra sönmüş oluyor. Sonda başlangıç gücünün yüzde {_p(left)} kadarı kalıyor.",
                    f"The voltage is down to half at {stamp(d['start'] + half)} and has faded {max(0, gone - half)} seconds later. In the end {_p(left)} percent of the strength is left.")
        return (f"Son üç saniye, kaydın güçlü bölümlerinin yüzde {_p(left)} kadarını taşıyor{': sona doğru zayıflama var ama kesilme yok' if left < 0.7 else ', yani bitişte bir çöküş yok'}. EEG kalbi doğrudan ölçmez.",
                f"The last three seconds carry {_p(left)} percent of the strong parts{': weaker towards the end, but not cut off' if left < 0.7 else ', so nothing collapses at the end'}. EEG does not measure the heart itself.")
    if item == 8:
        s = d["sigma"]
        word = (("uyku dışında iğcik sayılmaz; o anki dalga patlamasının parçası", "not counted as a spindle outside sleep; it belongs to the burst of that moment") if key not in {"sleep", "other"} else
                ("uzun ve güçlü, iğcik adayı olarak incelenmeli", "long and strong, a candidate worth checking") if s["times"] > 3 and s["long"] >= 0.5 else
                ("iğcik saymak için kısa ya da zayıf", "too short or weak to count as a spindle"))
        return (f"11-16 Hz bandındaki en belirgin kabarma {s['at']} anında: zeminin {s['times']:.1f} katı, en uzunu {s['long']:.1f} saniye. Bu, {word[0]}.",
                f"The clearest swell at 11-16 Hz comes at {s['at']}: {s['times']:.1f} times the background, the longest lasting {s['long']:.1f} seconds. It is {word[1]}.")
    if item == 9:
        (a, b), best, f0, f1, i = d["repeat"]
        if b - a >= 2:
            move = ((f"{f0:.1f} Hz’den {f1:.1f} Hz’e yavaşlıyor; büyük nöbetler biterken de böyle seyrekleşir", f"slows from {f0:.1f} to {f1:.1f} Hz, as large seizures do when they end") if f1 < 0.8 * f0 and key == "epilepsy" else
                    (f"{f0:.1f} Hz’den {f1:.1f} Hz’e geçiyor", f"moves from {f0:.1f} to {f1:.1f} Hz") if abs(f1 - f0) > 0.2 * f0 else (f"{f0:.1f} Hz’de sabit", f"stays at {f0:.1f} Hz"))
            return (f"En uzun düzenli bölüm {at(a)}-{at(b)} arasında, {(b - a) * WINDOW_S:.0f} saniye; ritim {move[0]}.",
                    f"The longest regular stretch runs from {at(a)} to {at(b)}, {(b - a) * WINDOW_S:.0f} seconds; the rhythm {move[1]}.")
        return (f"Dalga en çok {at(i)} civarında kendine benziyor (yüzde {_p(min(best, 1))}), ama bu düzen dört saniyeyi bulmuyor.",
                f"The wave resembles itself most near {at(i)} ({_p(min(best, 1))} percent), but that order does not last four seconds.")
    odd = int(np.sum(d["loud"] > 2.5 * d["mid"]))
    return (f"İncelenen {d['seconds']:.0f} saniyenin {odd} saniyesinde gerilim ortancanın 2,5 katını aşıyor{'; bunlar hareket de olabilir, nöbet de' if odd else ': sonucu bozacak sıçrama yok'}.",
            f"In {odd} of the {d['seconds']:.0f} seconds examined the voltage exceeds 2.5 times the median{'; that may be movement or a seizure' if odd else ': no jump that would spoil the result'}.")


# ------------------------------------------------------------ afterlife list


def reading(d: dict[str, Any], item: int, key: str) -> Pair | None:
    """The finding and its reading for an afterlife item."""
    names = d["names"]
    if item == 1:
        _, a, b = d["packed"]
        word = (("Çeşitlilik sona doğru artıyor; içeride anlatılacak daha çok şey birikiyor olabilir.", "Variety grows towards the end; there may be more to tell inside.") if b > a + 0.03 else
                ("Çeşitlilik sona doğru azalıyor; deneyim varsa giderek sadeleşiyor.", "Variety shrinks towards the end; if there is experience, it grows simpler.") if b < a - 0.03 else
                ("Çeşitlilik korunuyor; deneyimi taşıyabilecek zenginlik yarı yolda bozulmamış.", "Variety is kept; the richness that could carry experience did not break halfway."))
        return (f"İlk yarının yüzde {_p(a)} kadarı, ikinci yarının yüzde {_p(b)} kadarı tekrar etmeyen bilgi. {word[0]}",
                f"{_p(a)} percent of the first half and {_p(b)} percent of the second is information that does not repeat. {word[1]}")
    if item == 2:
        if not d["pairs"]:
            return ("Tek kanal var; bölgelerin birbirini duyup duymadığı bu kayıttan söylenemez, skor yalnızca sinyalin zenginliğine dayanıyor.",
                    "There is one channel; whether regions hear each other cannot be told, so the score rests on richness alone.")
        (a, b), hi, (p, q), lo = d["pairs"]
        word = (("Bölgeler neredeyse tek ses: bu, geniş bir farkındalıktan çok ortak bir dalgaya kapılmayı gösterir.", "The regions are nearly one voice: carried by a common wave rather than widely aware.") if lo > 0.9 else
                ("Birlikte ama aynı değiller: farkındalık için aranan denge budur.", "Together but not the same: the balance one looks for in awareness.") if lo > 0.4 else
                ("En uzak ikili birbirinden kopuk; ortak bir sahne kurulduğu söylenemez.", "The farthest pair is disconnected; a shared stage cannot be claimed."))
        if len(names) == 2:
            return (f"{names[a]} ile {names[b]} yüzde {_p(max(hi, 0))} benzer dalgalanıyor. {word[0]}", f"{names[a]} and {names[b]} move alike by {_p(max(hi, 0))} percent. {word[1]}")
        return (f"En yakın ikili {names[a]}-{names[b]} (yüzde {_p(max(hi, 0))}), en uzak ikili {names[p]}-{names[q]} (yüzde {_p(max(lo, 0))}). {word[0]}",
                f"The closest pair is {names[a]}-{names[b]} ({_p(max(hi, 0))} percent), the farthest {names[p]}-{names[q]} ({_p(max(lo, 0))} percent). {word[1]}")
    if item == 3:
        t = d["tie"]
        word = (("Yavaş dalga hızlıyı zamanlıyor; sessiz bir işleyişin izi olabilir.", "The slow wave times the fast one; a possible trace of silent work.") if t > 2 else
                ("Zayıf bir bağ var; tek başına bir işleyişi göstermeye yetmez.", "There is a weak tie, not enough to show such work by itself.") if t > 1.3 else
                ("Aralarında rastlantıdan güçlü bir bağ yok; bu kayıtta gizli bir işleyişe kanıt bulunmadı.", "Nothing beyond chance ties them; no evidence of hidden processing was found here."))
        return (f"Hızlı gama, teta dalgasının ritmine rastlantının {t:.1f} katı kadar uyuyor. {word[0]}", f"Fast gamma follows the theta rhythm {t:.1f} times as closely as chance. {word[1]}")
    if item == 4:
        s = d["theta_run"]
        if s["count"]:
            return (f"Hatırlamayla ilişkilendirilen teta bandında {s['count']} belirgin dalga paketi var; en güçlüsü {s['at']} anında, en uzunu {s['long']:.1f} saniye. Paketler anının kendisini değil, uygun zemini gösterir.",
                    f"The theta band, linked with remembering, holds {s['count']} clear packets; the strongest at {s['at']}, the longest {s['long']:.1f} seconds. They show fitting ground, not a memory itself.")
        return (f"Hatırlamayla ilişkilendirilen teta bandında belirgin bir paket yok; en yüksek an {s['at']}, zeminin yalnızca {s['times']:.1f} katı.",
                f"No clear packet stands out in the theta band, which is linked with remembering; its highest moment, {s['at']}, is only {s['times']:.1f} times the background.")
    if item == 5:
        i, a, b = d["jump"]
        s = d["sway"]
        word = (("Akış düzgün; telaş izi yok.", "The flow is even, without a trace of hurry.") if s < 0.2 else ("Akış dalgalı ama taşmıyor.", "The flow sways but does not spill.") if s < 0.5 else ("Akış sert iniş çıkışlarla bölünüyor; dinginlikten söz etmek zor.", "Harsh rises and falls break the flow; calm is hard to claim."))
        return (f"Güç saniyeden saniyeye ortalama yüzde {_p(s)} oynuyor; en sert değişim {stamp(d['start'] + i)} anında, {a:.0f} µV’dan {b:.0f} µV’a. {word[0]} Duygunun kendisi EEG’den okunamaz.",
                f"Strength varies by {_p(s)} percent; the sharpest change is at {stamp(d['start'] + i)}, from {a:.0f} to {b:.0f} µV. {word[1]} The feeling itself cannot be read from EEG.")
    if item == 6:
        lo, hi, t0, t1 = d["clock"]
        r = hi / max(lo, 1e-9)
        word = (("Tempo bu kadar açılınca süre duygusunun da esnemesi beklenir.", "With a pace that spreads this far, the sense of duration may stretch too.") if r > 2 else
                ("Tempo ılımlı geziniyor; zaman duygusu hafifçe kayabilir.", "The pace wanders mildly; the sense of time may shift a little.") if r > 1.35 else
                ("Tempo neredeyse hiç oynamıyor; zamanın büküldüğüne dair sinyalde bir iz yok.", "The pace hardly moves; nothing in the signal suggests that time bends."))
        return (f"Sinyalin ortalama hızı {lo:.1f} Hz ({t0}) ile {hi:.1f} Hz ({t1}) arasında geziniyor: {r:.1f} kat. {word[0]}",
                f"The mean speed of the signal ranges from {lo:.1f} Hz ({t0}) to {hi:.1f} Hz ({t1}): a factor of {r:.1f}. {word[1]}")
    if item == 7:
        part, long = d["slowed"]
        word = (("Dışarıya kapalı geçen süre açık geçenden uzun.", "More time is spent closed to the outside than open.") if part > 0.6 else ("Kapı bir açılıp bir kapanıyor.", "The door opens and closes.") if part > 0.15 else ("Dışarıya dönük ritimler neredeyse hiç geri çekilmiyor.", "The rhythms turned outwards hardly ever withdraw."))
        return (f"Zamanın yüzde {_p(part)} kadarında yavaş dalgalar baskın; en uzun kesintisiz dönem {long:.0f} saniye. {word[0]}",
                f"Slow waves rule {_p(part)} percent of the time; the longest unbroken spell is {long:.0f} seconds. {word[1]}")
    if item == 8:
        t, k, a, b = d["turn"]
        size = abs(b - a)
        word = (("Bu, gerçek bir geçiş sayılacak kadar büyük.", "That is large enough to count as a real passage.") if size > 0.25 else ("Bu bir eğilim, henüz bir geçiş değil.", "That is a leaning, not yet a passage.") if size > 0.1 else ("Bu kadar küçük bir oynama bir eşiğe işaret etmez.", "A shift this small does not point to a threshold."))
        return (f"En büyük bileşim değişimi {t} civarında: {NAMES[k][0]} payı yüzde {_p(a)} iken yüzde {_p(b)} oluyor. {word[0]}",
                f"The make-up changes most near {t}: {NAMES[k][1]} goes from {_p(a)} to {_p(b)} percent. {word[1]}")
    if item == 9:
        g = d["share"]["gamma"]
        n = len(names)
        word = (("Bu payın bir bölümü kas gerilimi olabilir; hızlı dalgalara dayanan yorumları temkinli oku.", "Part of this may be muscle; read anything built on fast waves with care.") if g > 0.05 else ("Kas kaynaklı parazit izi az.", "There is little sign of muscle noise."))
        return (f"Beyni {n} noktadan dinliyoruz; 30 Hz üstü payı yüzde {100 * g:.1f}. {word[0]} Derindeki yapılar bu kayıtta görünmüyor.",
                f"The brain is heard from {n} point{'s' if n > 1 else ''}; {100 * g:.1f} percent lies above 30 Hz. {word[1]} Deep structures are not visible here.")
    # the traits that set this recording apart from an ordinary waking one
    s = d["share"]
    usual = {"delta": 0.35, "theta": 0.14, "alpha": 0.32, "beta": 0.1, "gamma": 0.025}
    far = sorted(BANDS, key=lambda k: -abs(np.log((s[k] + 0.01) / (usual[k] + 0.01))))[:2]
    say = [(f"{NAMES[k][0]} {'yüksek' if s[k] > usual[k] else 'düşük'} (yüzde {_p(s[k])}, sakin uyanıklıkta kabaca {_p(usual[k])})",
            f"{'high' if s[k] > usual[k] else 'low'} {NAMES[k][1]} ({_p(s[k])} percent, roughly {_p(usual[k])} in calm waking)") for k in far]
    return (f"Bu kaydı en çok ayıran iki özellik: {say[0][0]} ve {say[1][0]}.", f"Two traits set this recording apart most: {say[0][1]} and {say[1][1]}.")


# -------------------------------------------------------------- quantum list


def quantum(d: dict[str, Any], item: int, runner: tuple[Pair, float] | None) -> Pair | None:
    """The finding that a quantum idea is held against."""
    names = d["names"]
    if item == 1:
        v = d["packed"][0]
        return (f"Bu kayıt kayıpsız sıkıştırıldığında yüzde {_p(v)} boyuta iniyor: geri kalan yüzde {_p(1 - v)} kendi içinden yeniden kurulabilen bilgi.",
                f"Packed without loss, this recording shrinks to {_p(v)} percent: the other {_p(1 - v)} percent can be rebuilt from within.")
    if item == 2:
        hz, keep = d["beat"]
        return (f"Bu kayıttaki {hz:.1f} Hz’lik ana ritim temposunu yaklaşık {keep:.2f} saniye koruyor. Bu sıradan bir dalga düzenidir; kuantum halinden trilyonlarca kat uzun yaşar.",
                f"The leading {hz:.1f} Hz rhythm keeps its beat for about {keep:.2f} seconds. That is ordinary wave order, living trillions of times longer than a quantum state.")
    if item == 3:
        s = d["fast"]
        return (f"Kuramın öne çıkardığı 40 Hz çevresinde {s['count']} kısa parlama var; en güçlüsü {s['at']} anında, {s['uv']:.1f} µV. Bunlar hücre topluluklarının sesi, mikrotübülün değil.",
                f"Around 40 Hz, which the theory favours, there are {s['count']} brief flares, the strongest at {s['at']} with {s['uv']:.1f} µV. They are the voice of cell crowds, not of microtubules.")
    if item == 4:
        if not d["pairs"]:
            return ("Tek kanal olduğu için bir eş aranamıyor.", "With a single channel there is no twin to look for.")
        ms = d["delay"]
        a, b = (names[0], names[-1]) if ms < 0 else (names[-1], names[0])
        if abs(ms) < 1e-6:
            return (f"{names[0]} ile {names[-1]} arasında ölçülebilir gecikme yok. Bunun olağan nedeni dolanıklık değil, iki elektrodun aynı kaynağı duymasıdır.",
                    f"No delay can be measured between {names[0]} and {names[-1]}. The ordinary reason is not entanglement: both electrodes hear one source.")
        return (f"{a}, {b} kanalının {abs(ms):.0f} milisaniye önünde gidiyor. Gecikme varsa haber yolla gelmiştir; dolanıklığa gerek kalmaz.",
                f"{a} runs {abs(ms):.0f} milliseconds ahead of {b}. Where there is delay, news travelled by road; no entanglement is needed.")
    if item == 5:
        dips = d["dips"]
        back = sum(b < len(d["loud"]) for _, b in dips)
        if not dips:
            return (f"Sinyal hiçbir saniyede ortancasının yüzde 60’ının altına düşmüyor (en düşük yüzde {_p(float(d['loud'].min()) / d['mid'])}); aşılacak bir duvar yok.",
                    f"The signal never falls below 60 percent of its median (lowest: {_p(float(d['loud'].min()) / d['mid'])} percent); there is no wall to cross.")
        if not back:
            return ("Sinyal tek bir çukura iniyor ve öbür yanda yeniden belirmiyor.", "The signal sinks into one dip and does not reappear on the far side.")
        return (f"Sinyal {len(dips)} kez derin bir çukura iniyor ve {back} kez öbür yanda yeniden beliriyor{'; sonuncusundan dönmüyor' if back < len(dips) else ''}.",
                f"The signal sinks into a deep dip {len(dips)} times and reappears on the far side {back} times{'; it does not return from the last' if back < len(dips) else ''}.")
    if item == 6:
        t, long = d["hold"]
        return (f"Bu kayıtta gücün en uzun süre yerinde durduğu dönem {t} noktasında başlıyor ve {long:.0f} saniye sürüyor. Onu donduran bakış değil, beynin kendi dengesi.",
                f"The longest spell of steady strength starts at {t} and lasts {long:.0f} seconds. What holds it still is not a gaze but the brain's own balance.")
    if item == 7:
        if not runner or runner[1] < 0.02:
            return ("Ölçümler bu kaydı tek bir hale koyuyor; ikinci bir okuma yüzde 2’yi bile bulmuyor.", "The measurements place this recording in one state; no second reading reaches even 2 percent.")
        return (f"Sinyalin açık bıraktığı ikinci okuma “{runner[0][0]}”, yüzde {_p(runner[1])} benzerlikle. Bu bir evren değil, ölçümün belirsizliğidir.",
                f"The second reading left open is “{runner[0][1]}”, at {_p(runner[1])} percent resemblance. That is not a universe but the uncertainty of measurement.")
    if item == 8:
        if not d["pairs"]:
            return ("Tek noktadan yüzey haritası çıkmaz; burada ilkenin karşılığı aranamıyor.", "One point makes no surface map; the idea cannot be tested here.")
        k, v = d["rebuilt"]
        return (f"{names[k]} kanalı silinse diğerlerinden yüzde {_p(v)} kadarı geri kurulabilirdi. {'Yüzeyin parçaları bütünü tekrar ediyor.' if v > 0.8 else 'Kalan kısım yalnızca orada yazılı.'}",
                f"If {names[k]} were erased, {_p(v)} percent of it could be rebuilt from the others. {'Parts of the surface repeat the whole.' if v > 0.8 else 'The rest is written only there.'}")
    if item == 9:
        a, b = d["parts"]
        e = (b / max(a, 1e-9)) ** 2
        if e < 0.02:
            return ("Dalganın taşıdığı enerjinin yüzde 2’sinden azı sona ulaşıyor. Aradaki fark silinmiş hatıra değil, birlikte ateşlemeyi bırakmış hücrelerdir.",
                    "Less than 2 percent of the energy carried by the wave reaches the end. The difference is not erased memory but cells that stopped firing together.")
        return (f"Dalganın taşıdığı enerji baştan sona {e:.2f} katına {'iniyor' if e < 0.95 else 'çıkıyor' if e > 1.05 else 'ulaşıyor, yani yerinde sayıyor'}. {'Aradaki fark silinmiş hatıra değil, senkronunu yitirmiş hücrelerdir.' if e < 0.95 else 'Bu bölümde sönen bir düzen ölçülmedi.'}",
                f"The energy carried by the wave ends at {e:.2f} times its beginning. {'The difference is not erased memory but cells that lost step.' if e < 0.95 else 'No fading order was measured in this section.'}")
    return None
