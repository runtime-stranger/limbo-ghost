"""What makes one recording different from another, in numbers and sentences.

The film, the 3D scene and both lists of ten use these measurements, so two
recordings of the same state still tell two different stories.
"""

from __future__ import annotations

from typing import Any

import numpy as np

Pair = tuple[str, str]

# The shape each state takes in the 3D scene.
STATE_FORM: dict[str, str] = {
    "terminal": "tunnel", "dream": "dunes", "sleep": "ocean", "epilepsy": "burst",
    "anesthesia": "lattice", "meditation": "lotus", "normal": "halo", "other": "mobius",
}
# Shapes for the descent, for a turn without a change of state, and for the return.
FILM_FORMS: dict[str, tuple[str, str, str]] = {
    "terminal": ("hourglass", "dissolve", "dissolve"), "dream": ("spiral", "mobius", "halo"),
    "sleep": ("ocean", "spiral", "lotus"), "epilepsy": ("lattice", "spiral", "network"),
    "anesthesia": ("hourglass", "dissolve", "halo"), "meditation": ("ocean", "halo", "spiral"),
    "normal": ("lattice", "network", "brain"), "other": ("network", "spiral", "dissolve"),
}
# Titles of the descent, the threshold and the return.
FILM_TITLES: dict[str, tuple[Pair, Pair, Pair]] = {
    "terminal": (("Işıklar sönerken", "As the lights go out"),
                 ("Tünelin ağzı", "The mouth of the tunnel"),
                 ("Aletin sustuğu yer", "Where the instrument falls silent")),
    "dream": (("Yukarı akan merdivenler", "Stairs that flow upwards"),
              ("İkinci ay", "The second moon"), ("Sabaha dönüş", "Back towards morning")),
    "sleep": (("Gece bekçileri", "The night shift"), ("En derin yer", "The deepest place"),
              ("Yüzeye doğru", "Towards the surface")),
    "epilepsy": (("Herkes aynı anda", "Everyone at once"),
                 ("Fırtınanın ortası", "The heart of the storm"),
                 ("Yağmur diniyor", "The rain stops")),
    "anesthesia": (("Durmuş saatler", "Stopped clocks"), ("Kristal koridor", "Crystal corridor"),
                   ("Kilitli olmayan kapı", "The unlocked door")),
    "meditation": (("Balık gibi düşünceler", "Thoughts like fish"),
                   ("Açılan yapraklar", "Opening petals"),
                   ("Gölü yanına almak", "Taking the lake along")),
    "normal": (("Bodrumdaki alışkanlıklar", "Habits in the basement"),
               ("Açık kapılar", "Open doors"), ("Başladığı yer", "Where it began")),
    "other": (("Sisin içindeki ses", "A sound in the fog"),
              ("Köprünün ortası", "Halfway across the bridge"),
              ("Sis dağılırsa", "If the fog lifts")),
}
# Other explanations a neurologist would keep in mind.
DIFFERENTIAL: dict[str, Pair] = {
    "dream": ("uykuya dalış evresi, uykulu uyanıklık", "the onset of sleep, drowsiness"),
    "sleep": ("sakinleştirici etkisi", "the effect of a sedative"),
    "epilepsy": ("çiğneme, titreme, hareket", "chewing, tremor, movement"),
    "anesthesia": ("çok derin uyku, ilaç etkisi", "very deep sleep, the effect of medication"),
    "meditation": ("gözler kapalı sıradan dinlenme", "ordinary rest with closed eyes"),
    "normal": ("hafif uykululuk", "slight drowsiness"),
    "other": ("hareket, gürültü ya da haller arası bir geçiş",
              "movement, noise or a passage between states"),
}
# How each of the ten readings sounds at a low, middle and high score.
LEVELS: dict[int, tuple[Pair, Pair, Pair]] = {
    1: (("Bu kayıtta o zemin çok incelmiş.", "In this recording that ground has worn very thin."),
        ("Bu kayıtta zemin kısmen ayakta.", "In this recording the ground is partly there."),
        ("Bu kayıtta zemin sağlam görünüyor.", "In this recording the ground looks firm.")),
    2: (("Burada pencere neredeyse kapalı.", "Here the window is almost closed."),
        ("Burada pencere aralık.", "Here the window is ajar."),
        ("Burada pencere açık.", "Here the window is open.")),
    3: (("Bu sinyalde arka plan işine dair az iz var.",
         "This signal holds little trace of background work."),
        ("Bu sinyalde arka planda bir hareket seçiliyor.",
         "Some background activity can be made out in this signal."),
        ("Bu sinyalde arka plan hayli kalabalık.", "The background of this signal is busy.")),
    4: (("Bu kayıtta buna uyan iz zayıf.", "The matching trace is weak in this recording."),
        ("Bu kayıtta buna kısmen uyan bir iz var.", "This recording matches it in part."),
        ("Bu kayıtta buna uyan iz güçlü.", "The matching trace is strong in this recording.")),
    5: (("Bu kaydın ritmi dingin görünmüyor.", "The rhythm of this recording does not look calm."),
        ("Bu kaydın ritmi orta derecede dingin.", "The rhythm of this recording is fairly calm."),
        ("Bu kaydın ritmi dingin.", "The rhythm of this recording is calm.")),
    6: (("Burada zaman duygusunu değiştirecek belirgin bir iz yok.",
         "Nothing here clearly points to a changed sense of time."),
        ("Burada zaman biraz esneyebilir.", "Here time may stretch a little."),
        ("Burada zaman duygusu belirgin biçimde değişebilir.",
         "Here the sense of time may change markedly.")),
    7: (("Burada dış dünyayla bağ açık.", "Here the link to the outside world is open."),
        ("Burada dış dünya yarı duyuluyor.", "Here the outside world is half heard."),
        ("Burada dış dünya çok uzakta.", "Here the outside world is far away.")),
    8: (("Ölçümler bunu zayıf destekliyor.", "The measurements support this weakly."),
        ("Ölçümler bunu kısmen destekliyor.", "The measurements support this in part."),
        ("Ölçümler bunu güçlü destekliyor.", "The measurements support this strongly.")),
    9: (("Bu kayıtta görünenler yorum için yeterli.",
         "What is visible in this recording is enough for a reading."),
        ("Bu kaydın yorumunu temkinli oku.", "Read the interpretation of this one with care."),
        ("Bu kayıtta görünmeyen, görünenden fazla.",
         "In this recording more is hidden than visible.")),
    10: (("Bu kayıtta benzerlik düşük.", "The resemblance is low in this recording."),
         ("Bu kayıtta benzerlik orta düzeyde.", "The resemblance is moderate in this recording."),
         ("Bu kayıtta benzerlik yüksek.", "The resemblance is high in this recording.")),
}


def level(item: int, score: float) -> Pair:
    """Return the sentence for a reading at this score."""
    return LEVELS[item][0 if score < 0.35 else 1 if score < 0.65 else 2]


def stamp(seconds: float) -> str:
    """Write a moment in the recording as m:ss or h:mm:ss."""
    s = max(0, round(seconds))
    if s >= 3600:
        return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"
    return f"{s // 60}:{s % 60:02d}"


def measure(data: np.ndarray, fs: float, start: float, f: dict[str, float]) -> dict[str, Any]:
    """Measure rhythm, strongest and calmest moments of the shown section."""
    step = max(1, round(fs))
    n = data.shape[1] // step
    x = data[:, : n * step].astype(float)
    parts = x.reshape(len(x), n, step)
    power = np.median(np.std(parts, axis=-1), axis=0)
    strong = max(float(np.percentile(power, 80)), 1e-9)
    width = max(1, round(fs * 0.02))
    smooth = np.apply_along_axis(np.convolve, 1, x, np.ones(width) / width, "same")
    smooth = smooth.reshape(len(x), n, step)
    smooth = smooth - smooth.mean(axis=-1, keepdims=True)
    turns = np.sum(np.diff(np.signbit(smooth), axis=-1), axis=-1) / 2
    awake = power > 0.3 * strong
    rate = float(np.median(turns[:, awake])) if awake.any() else 0.0
    # Edges of a section are often cut mid-wave, so the outer seconds do not compete.
    inner = power[1:-1] if n > 4 else power
    first = 1 if n > 4 else 0
    loud = np.flatnonzero(power > max(0.3 * strong, 2.0))
    return {
        "rate": rate, "peak_s": start + first + int(np.argmax(inner)),
        "calm_s": start + first + int(np.argmin(inner)),
        "last_s": start + int(loud[-1]) + 1 if loud.size else None,
        "slow": float(f["delta"] + f["theta"]), "features": f,
    }


def rhythm(p: dict[str, Any]) -> Pair:
    """Describe the pace of the waves."""
    r = p["rate"]
    if r < 0.5:
        return ("Sayılabilecek kadar güçlü bir dalga yok.", "No wave is strong enough to count.")
    pace = ("ağır", "slow") if r < 4 else ("sakin", "easy") if r < 9 else ("çevik", "brisk")
    return (f"Dalgalar saniyede yaklaşık {r:.0f} kez inip kalkıyor: {pace[0]} bir tempo.",
            f"The waves rise and fall about {r:.0f} times a second: a pace that is {pace[1]}.")


def moments(p: dict[str, Any]) -> Pair:
    """Name the strongest and the calmest second."""
    a, b = stamp(p["peak_s"]), stamp(p["calm_s"])
    return (f"En güçlü an {a}, en sakin an {b} noktasında.",
            f"The strongest moment is at {a}, the calmest at {b}.")


def ground(p: dict[str, Any]) -> Pair:
    """Describe the balance of slow and fast waves."""
    s = 100 * p["slow"]
    kind = ("zemin yumuşak ve derin", "the ground is soft and deep") if s > 75 else (
        "zemin dengeli", "the ground is even") if s > 45 else (
        "zemin sert ve uyanık", "the ground is firm and awake")
    return (f"Yavaş dalgaların payı yüzde {s:.0f}: {kind[0]}.",
            f"Slow waves make up {s:.0f} percent: {kind[1]}.")


def silence(p: dict[str, Any], total_s: float) -> Pair:
    """Say when the last strong wave was seen."""
    if p["last_s"] is None:
        return ("Bu kayıtta güçlü bir dalga hiç görünmüyor.",
                "No strong wave appears in this recording at all.")
    rest = max(0, round(total_s - p["last_s"]))
    return (f"Son güçlü dalga {stamp(p['last_s'])} noktasında; ardından {rest} saniye geçiyor.",
            f"The last strong wave is at {stamp(p['last_s'])}; {rest} seconds follow it.")


def signature(key: str, p: dict[str, Any], total_s: float) -> Pair:
    """Return the measured sentence that best characterises this state."""
    f = p["features"]
    pc = {k: round(100 * float(f[k])) for k in
          ("alpha", "beta", "gamma", "delta", "theta", "suppressed", "rhythmicity")}
    fast = round(100 * float(f["beta"] + f["gamma"]))
    if key == "terminal":
        return silence(p, total_s)
    return {
        "dream": (f"Teta payı yüzde {pc['theta']}, arka plan eğimi {f['slope']:.1f}: rüyanın izi.",
                  f"Theta is {pc['theta']} percent, the background slope {f['slope']:.1f}: "
                  "the mark of a dream."),
        "sleep": (f"Delta payı yüzde {pc['delta']}, dakikada {f['spindles_per_min']:.0f} uyku "
                  "iğciği.",
                  f"Delta is {pc['delta']} percent, with {f['spindles_per_min']:.0f} sleep "
                  "spindles a minute."),
        "epilepsy": (f"Dalga kendini yüzde {pc['rhythmicity']} aynılıkla yineliyor.",
                     f"The wave repeats itself with {pc['rhythmicity']} percent sameness."),
        "anesthesia": (f"Kaydın yüzde {pc['suppressed']} kadarı sessiz, delta payı yüzde "
                       f"{pc['delta']}.",
                       f"{pc['suppressed']} percent is silent; delta makes up {pc['delta']} "
                       "percent."),
        "meditation": (f"Alfa payı yüzde {pc['alpha']}, teta payı yüzde {pc['theta']}.",
                       f"Alpha is {pc['alpha']} percent, theta {pc['theta']} percent."),
        "normal": (f"Alfa payı yüzde {pc['alpha']}, hızlı dalgaların payı yüzde {fast}.",
                   f"Alpha is {pc['alpha']} percent, fast waves {fast} percent."),
    }.get(key, (f"Alfa yüzde {pc['alpha']}, delta yüzde {pc['delta']}: tek bir hale oturmuyor.",
                f"Alpha is {pc['alpha']} percent, delta {pc['delta']} percent: no single state "
                "fits."))


def impression(key: str, name: Pair, manual: bool, conf: float, p: dict[str, Any],
               total_s: float) -> Pair:
    """Write the neurological impression: finding, grounds, certainty, alternatives."""
    sign, other = signature(key, p, total_s), DIFFERENTIAL.get(key, ("", ""))
    if key == "other":
        head = ("Nörolojik izlenim: belirli bir durum adı konamıyor.",
                "Neurological impression: no specific state can be named.")
    elif manual:
        head = (f"Senin seçtiğin okuma: {name[0]}. Ölçümlerin buna verdiği destek yüzde "
                f"{100 * conf:.0f}.",
                f"The reading you chose: {name[1]}. The measurements support it by "
                f"{100 * conf:.0f} percent.")
    else:
        sure = ("güçlü", "strong") if conf >= 0.65 else ("orta", "moderate") if conf >= 0.4 else (
            "zayıf", "weak")
        head = (f"Nörolojik izlenim: {name[0]}. Kanıt {sure[0]} (yüzde {100 * conf:.0f}).",
                f"Neurological impression: {name[1]}. The evidence is {sure[1]} "
                f"({100 * conf:.0f} percent).")
    if key == "terminal":  # its description already lists the look-alikes
        return f"{head[0]} {sign[0]}", f"{head[1]} {sign[1]}"
    return (f"{head[0]} {sign[0]} Akılda tutulacak diğer nedenler: {other[0]}.",
            f"{head[1]} {sign[1]} Other causes to keep in mind: {other[1]}.")
