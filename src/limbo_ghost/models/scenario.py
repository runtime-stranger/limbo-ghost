"""Signal-based EEG scenario recognition (afterlife/terminal, dream, sleep, ...).

The classifier looks at the recording itself, not at its file name. It extracts
a small set of textbook EEG markers (suppression, voltage decay, alpha peak,
slow waves, spindles, rhythmic high-voltage discharges, ...) and scores every
scenario with transparent, hand-written rules.

Thresholds were set on textbook ranges and on four public PhysioNet recordings
(see the README for the measured agreement). That is a sanity check, not a
clinical validation. Scores express how closely a signal resembles a pattern;
they are not diagnoses, and not probabilities that an experience (or an
afterlife) took place.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import signal

SCENARIOS: tuple[str, ...] = (
    "terminal", "dream", "sleep", "epilepsy", "anesthesia", "meditation", "normal",
)

# Below this winning share the recording is reported as "other" (undecided).
MIN_SHARE: float = 0.30
# Peak-to-peak voltage under which a half-second segment counts as suppressed.
SUPPRESSION_UV: float = 10.0

# Below this the electrode is not measuring anything at all.
NO_SIGNAL_UV: float = 0.05

_NON_EEG: tuple[str, ...] = (
    "ecg", "ekg", "eog", "emg", "resp", "spo2", "sao2", "airflow", "flow", "temp",
    "annot", "status", "trigger", "marker", "event", "pulse", "snore", "time",
)


@dataclass(frozen=True)
class ScenarioFeatures:
    """Interpretable markers measured on one recording (amplitudes in uV)."""

    rms_uv: float
    suppressed: float
    trailing_silence: float
    decay: float
    bursts_per_min: float
    delta: float
    theta: float
    alpha: float
    beta: float
    gamma: float
    alpha_peak: float
    spindles_per_min: float
    surge: float
    rhythmicity: float
    peak_hz: float
    synchrony: float
    slope: float          # steepness of the 1/f background (log-log)
    sigma_peak: float     # 11-16 Hz height above that background (log10)
    theta_peak: float     # 4-8 Hz height above that background (log10)
    slow_ratio: float     # delta amplitude / theta amplitude

    def to_dict(self) -> dict[str, float]:
        """Return the markers rounded for JSON output."""
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


def pick_eeg_channels(names: list[str]) -> list[int]:
    """Return indices of channels that look like EEG (all, if none do)."""
    keep = [i for i, n in enumerate(names) if not any(k in n.lower() for k in _NON_EEG)]
    return keep or list(range(len(names)))


def to_microvolts(data: np.ndarray) -> tuple[np.ndarray, str]:
    """Centre a recording and bring it to microvolts.

    Returns:
        ``(data_uv, unit)`` where unit is ``"uV"``, ``"V"`` (converted) or
        ``"normalized"`` (z-scored input, given a nominal 20 uV scale because
        its true voltage is unknown).
    """
    x = np.nan_to_num(np.asarray(data, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    x = x - np.median(x, axis=-1, keepdims=True)
    sd = np.std(x, axis=-1)
    top = float(np.max(sd)) if sd.size else 0.0
    if 0.0 < top < 2e-3:
        return x * 1e6, "V"
    if top > 0.0 and np.all(np.abs(sd - 1.0) < 0.02):
        return x * 20.0, "normalized"
    return x, "uV"


def _runs(mask: np.ndarray) -> int:
    """Count separate runs of ``True``."""
    m = np.concatenate(([0], mask.astype(int), [0]))
    return int(np.sum(np.diff(m) == 1))


def extract_scenario_features(data_uv: np.ndarray, fs: float) -> ScenarioFeatures:
    """Measure scenario markers on a ``(channels, samples)`` array in uV."""
    x = np.atleast_2d(np.asarray(data_uv, dtype=np.float64))
    n = x.shape[-1]
    if n < int(fs):
        raise ValueError("At least one second of signal is required.")
    high = min(45.0, 0.45 * fs)
    sos = signal.butter(4, [0.5, high], btype="bandpass", fs=fs, output="sos")
    x = signal.sosfiltfilt(sos, x, axis=-1, padlen=min(n - 1, int(3 * fs)))
    for mains in (50.0, 60.0):  # line hum must not hide a silent recording
        if mains < 0.48 * fs:
            b, a = signal.iirnotch(mains, 10.0, fs=fs)
            x = signal.filtfilt(b, a, x, axis=-1, padlen=min(n - 1, int(fs)))

    half = max(1, int(0.5 * fs))
    segs = x[:, : n // half * half].reshape(x.shape[0], -1, half)
    ptp = np.median(np.ptp(segs, axis=-1), axis=0)
    seg_rms = np.median(np.sqrt(np.mean(segs**2, axis=-1)), axis=0)
    quiet = ptp < SUPPRESSION_UV
    # One isolated blip (a twitch, a bump of the cable) does not end a silence.
    steady = quiet if quiet.size < 5 else signal.medfilt(quiet.astype(float), 5) > 0.5
    steady[-1:] = quiet[-2:].any()
    loud_at = np.flatnonzero(~steady)
    trailing = 1.0 if loud_at.size == 0 else 1.0 - (loud_at[-1] + 1) / quiet.size
    # Voltage drop into the closing silence (or, without one, the last third).
    cut = int(loud_at[-1]) + 1 if loud_at.size and trailing > 0 else quiet.size * 2 // 3
    early, late = seg_rms[:cut] if cut else seg_rms, seg_rms[cut:]
    decay = float(np.log10((np.mean(early) + 0.5) / (np.mean(late) + 0.5)))
    minutes = n / fs / 60.0

    nper = min(n, int(4 * fs))
    freqs, psd = signal.welch(x, fs=fs, nperseg=nper, axis=-1)
    p = np.median(psd, axis=0)

    def band(lo: float, hi: float) -> np.ndarray:
        return (freqs >= lo) & (freqs < hi)

    total = float(np.sum(p[band(0.5, high)])) or 1.0
    rel = {
        name: float(np.sum(p[band(lo, hi)])) / total
        for name, (lo, hi) in {
            "delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
            "beta": (13, 30), "gamma": (30, high),
        }.items()
    }
    # Rhythms are peaks above the 1/f background; the background itself is
    # flatter in waking and gets steeper from REM to deep sleep.
    top = min(35.0, high - 3)
    log_f, log_p = np.log10(np.maximum(freqs, 0.01)), np.log10(p + 1e-6)
    fit = band(2, 7) | band(16, top)
    slope, level = np.polyfit(log_f[fit], log_p[fit], 1)
    above_bg = log_p - (slope * log_f + level)
    alpha_peak, sigma_peak, theta_peak = (
        float(np.max(above_bg[band(lo, hi)])) for lo, hi in ((8, 13), (11, 16), (4, 8))
    )
    slow_ratio = float(np.sqrt(np.sum(p[band(0.5, 4)]) / (np.sum(p[band(4, 8)]) + 1e-9)))

    # Spindles: 0.4-3 s runs where the 11-16 Hz envelope clearly rises.
    ssos = signal.butter(4, [11.0, 16.0], btype="bandpass", fs=fs, output="sos")
    sig = signal.sosfiltfilt(ssos, x, axis=-1, padlen=min(n - 1, int(3 * fs)))
    env = np.median(np.abs(signal.hilbert(sig, axis=-1)), axis=0)
    win = max(1, int(0.2 * fs))
    env = np.convolve(env, np.ones(win) / win, mode="same")
    above = env > max(4.0, 2.5 * float(np.median(env)))
    edges = np.flatnonzero(np.diff(np.concatenate(([0], above.astype(int), [0]))))
    lengths = (edges[1::2] - edges[::2]) / fs
    spindles = float(np.sum((lengths >= 0.4) & (lengths <= 3.0)))

    # Rhythmic discharge: does the waveform repeat itself 2-12 times a second?
    # Taken from the most repetitive 5 s so that a brief run is not averaged away.
    rsos = signal.butter(3, [2.0, 20.0], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(rsos, x, axis=-1, padlen=min(n - 1, int(3 * fs)))
    w = min(n, int(5 * fs))
    lag_lo, lag_hi = int(fs / 12), int(fs / 2)
    rhythmicity, peak_hz = 0.0, 0.0
    for start in range(0, n - w + 1, w):
        part = y[:, start:start + w]
        spec = np.abs(np.fft.rfft(part, 2 * w, axis=-1)) ** 2
        ac = np.fft.irfft(spec, axis=-1)[:, : lag_hi + 1]
        ac = np.median(ac / (ac[:, :1] + 1e-9), axis=0)
        peaks, _ = signal.find_peaks(ac[lag_lo:])
        if peaks.size:
            at = int(peaks[np.argmax(ac[lag_lo + peaks])]) + lag_lo
            if ac[at] > rhythmicity:
                rhythmicity, peak_hz = float(ac[at]), fs / at

    if x.shape[0] > 1 and float(np.min(np.std(x, axis=-1))) > 1e-9:
        c = np.corrcoef(x)
        synchrony = float(np.mean(np.abs(c[np.triu_indices(x.shape[0], 1)])))
    else:
        synchrony = 0.0

    return ScenarioFeatures(
        rms_uv=float(np.median(np.sqrt(np.mean(x**2, axis=-1)))),
        suppressed=float(np.mean(quiet)),
        trailing_silence=float(trailing),
        decay=decay,
        bursts_per_min=_runs(~quiet) / max(minutes, 1e-6),
        delta=rel["delta"], theta=rel["theta"], alpha=rel["alpha"],
        beta=rel["beta"], gamma=rel["gamma"],
        alpha_peak=alpha_peak,
        spindles_per_min=spindles / max(minutes, 1e-6),
        surge=float(np.percentile(seg_rms, 95) / (np.median(seg_rms) + 0.5)),
        rhythmicity=rhythmicity,
        peak_hz=float(peak_hz),
        synchrony=synchrony,
        slope=float(slope), sigma_peak=sigma_peak, theta_peak=theta_peak,
        slow_ratio=slow_ratio,
    )


def _up(v: float, lo: float, hi: float) -> float:
    """Ramp from 0 at ``lo`` to 1 at ``hi``."""
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))


def score_scenarios(f: ScenarioFeatures, baseline_uv: float | None = None) -> dict[str, float]:
    """Score each scenario 0-1 from its textbook markers.

    Args:
        f: Measured markers.
        baseline_uv: Usual wave strength of the same recording, if known. A
            seizure is judged against it, because scalp voltage varies between
            people and electrode placements.
    """
    fading = _up(f.trailing_silence, 0.08, 0.2) * _up(f.decay, 0.15, 0.4)
    active = (1.0 - _up(f.suppressed, 0.15, 0.6)) * (1.0 - 0.8 * fading)
    # Seizure: waves both far stronger than usual and strikingly repetitive.
    strong = _up(max(f.rms_uv, f.rms_uv * f.surge), 60, 110)
    if baseline_uv:
        strong = max(0.5 * strong, _up(f.rms_uv / baseline_uv, 1.8, 2.8) * _up(f.rms_uv, 30, 60))
    # Deep sleep can be strong and regular too, but its background is steeper.
    seizure = strong * _up(f.rhythmicity, 0.34, 0.46) * _up(f.slope, -2.95, -2.7) * active
    # Alternating bursts and silence that does not die away.
    burst_supp = (
        _up(f.suppressed, 0.15, 0.4) * (1 - _up(f.suppressed, 0.92, 1.0))
        * _up(f.bursts_per_min, 3, 8) * (1 - _up(f.trailing_silence, 0.2, 0.4))
    )
    flat = _up(f.suppressed, 0.9, 1.0)
    calm = 1 - seizure
    awake = _up(f.slope, -2.05, -1.75) * (1 - _up(f.slope, -0.7, -0.4))
    steep = 1 - _up(f.slope, -2.75, -2.45)
    between = (1 - steep) * (1 - _up(f.slope, -2.05, -1.8))
    spindly = _up(f.sigma_peak, 0.35, 0.65) * _up(f.spindles_per_min, 0.5, 2)
    slow = _up(f.slow_ratio, 1.9, 2.4)
    # Continuous strong alpha on slow waves, without the comings and goings of spindles.
    alpha_coma = (
        steep * _up(f.alpha_peak, 1.3, 1.7) * _up(f.alpha, 0.08, 0.2)
        * (1 - _up(f.spindles_per_min, 1, 4))
    )
    # A strong theta peak tilts the measured background, hence the wider margin.
    inward = (
        _up(f.theta_peak, 0.6, 0.85) * _up(f.alpha_peak, 0.9, 1.2)
        * _up(f.synchrony, 0.3, 0.6) * _up(f.slope, -2.4, -2.15)
    )
    return {
        "terminal": max(flat, fading),
        "epilepsy": seizure,
        "anesthesia": max(burst_supp, alpha_coma * active),
        "sleep": active * calm * (1 - alpha_coma) * max(steep * slow, 0.9 * spindly * (1 - awake)),
        "dream": active * calm * between * (1 - slow) * (1 - spindly)
        * (1 - inward),
        "meditation": active * calm * inward,
        "normal": active * calm * awake * (1 - 0.9 * inward),
    }


def _evidence(key: str, f: ScenarioFeatures) -> list[dict[str, str]]:
    """Explain the decision with measured numbers in plain language."""
    pct = {k: f"%{100 * getattr(f, k):.0f}" for k in ("delta", "theta", "alpha", "beta", "gamma")}
    pen = {k: v[1:] + "%" for k, v in pct.items()}

    def item(tr: str, en: str, val_tr: str, val_en: str | None = None) -> dict[str, str]:
        return {"text_tr": tr, "text_en": en, "value_tr": val_tr, "value_en": val_en or val_tr}

    silence = item(
        "Kaydın sessiz (10 µV altı) bölümü", "Share of the recording that is silent (under 10 µV)",
        f"%{100 * f.suppressed:.0f}", f"{100 * f.suppressed:.0f}%",
    )
    volt = item("Ortalama dalga gücü", "Average wave strength", f"{f.rms_uv:.0f} µV")
    slow = item("Yavaş (delta) dalgaların payı", "Share of slow (delta) waves",
                pct["delta"], pen["delta"])
    theta = item("Teta dalgalarının payı", "Share of theta waves", pct["theta"], pen["theta"])
    alpha = item("Alfa (sakin uyanıklık) payı", "Share of alpha (calm wakefulness)",
                 pct["alpha"], pen["alpha"])
    fast = item("Hızlı (beta + gama) dalgaların payı", "Share of fast (beta + gamma) waves",
                f"%{100 * (f.beta + f.gamma):.0f}", f"{100 * (f.beta + f.gamma):.0f}%")
    spind = item("Uyku iğciği (kısa 11-16 Hz dalga paketleri)",
                 "Sleep spindles (short 11-16 Hz packets)",
                 f"{f.spindles_per_min:.0f}/dk", f"{f.spindles_per_min:.0f}/min")
    sync = item("Bölgelerin birlikte salınımı", "Regions moving together",
                f"%{100 * f.synchrony:.0f}", f"{100 * f.synchrony:.0f}%")
    return {
        "terminal": [silence, item(
            "Kaydın sonundaki kesintisiz sessizlik", "Unbroken silence at the end of the recording",
            f"%{100 * f.trailing_silence:.0f}", f"{100 * f.trailing_silence:.0f}%",
        ), item("Son bölüm / ilk bölüm dalga gücü", "Wave strength, last part vs first part",
                f"%{100 * 10 ** -f.decay:.0f}", f"{100 * 10 ** -f.decay:.0f}%")],
        "epilepsy": [item(
            "Dalganın kendini tekrar etme gücü", "How strongly the wave repeats itself",
            f"%{100 * f.rhythmicity:.0f}", f"{100 * f.rhythmicity:.0f}%",
        ), item("Baskın ritim", "Dominant rhythm", f"{f.peak_hz:.1f} Hz"), volt],
        "sleep": [slow, spind, volt],
        "dream": [theta, alpha, volt],
        "anesthesia": [silence, slow, alpha],
        "meditation": [theta, alpha, sync],
        "normal": [alpha, fast, slow],
    }.get(key, [slow, theta, alpha])


def evidence_for(key: str, features: dict[str, float]) -> list[dict[str, str]]:
    """Return the evidence lines of ``key`` for already measured features."""
    return _evidence(key, ScenarioFeatures(**features))


def classify_scenario(
    data: np.ndarray, fs: float, baseline_uv: float | None = None, known_unit: bool = False,
) -> dict[str, Any]:
    """Recognise the scenario of a recording from its signal.

    Args:
        data: ``(channels, samples)`` recording, in volts or microvolts.
        fs: Sampling rate in hertz.
        baseline_uv: Usual wave strength of the whole recording, if known.
        known_unit: ``True`` when ``data`` is certainly in microvolts.

    Returns:
        ``key`` (one of :data:`SCENARIOS` or ``"other"``), ``confidence``,
        normalized ``scores``, plain-language ``evidence`` and ``features``.
    """
    x = np.atleast_2d(data)
    x, unit = (x, "uV") if known_unit else to_microvolts(x)
    f = extract_scenario_features(x, fs)
    raw = score_scenarios(f, baseline_uv)
    if f.rms_uv < NO_SIGNAL_UV:
        # Even a silent brain leaves amplifier noise. Exact zero is a loose
        # cable or an empty channel, and must not be read as death.
        raw, unit = dict.fromkeys(raw, 0.0), "empty"
    # A constant "undecided" mass keeps weak evidence from looking certain.
    total = sum(raw.values()) + 0.25
    scores = {k: round(v / total, 4) for k, v in raw.items()}
    best = max(scores, key=lambda k: scores[k])
    key = best if scores[best] >= MIN_SHARE else "other"
    return {
        "key": key,
        "confidence": scores[best],
        "scores": scores,
        "evidence": _evidence(key, f),
        "features": f.to_dict(),
        "unit": unit,
    }
