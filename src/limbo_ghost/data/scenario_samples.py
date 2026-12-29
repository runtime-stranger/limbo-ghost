"""Synthetic example recordings, one per scenario, for demos and tests.

These are mathematical imitations of textbook EEG patterns. They contain no
patient data and must not be used as evidence of clinical accuracy.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from limbo_ghost.models.scenario import SCENARIOS

# Special situations. The signal imitates published descriptions; the state is still
# recognised from the signal, and only the known context gives these their own story.
SPECIAL: tuple[str, ...] = (
    "cardiac", "tonic", "dmt", "touch", "lucid", "syncope",
    "focal", "panic", "benzo", "caffeine", "lsd", "ketamine", "wound", "burn", "love", "pleasure",
    "bleed", "weed", "weedend",
)


def _noise(rng: np.random.Generator, n: int, fs: float, lo: float, hi: float) -> np.ndarray:
    """Band-limited noise with unit standard deviation."""
    sos = signal.butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, rng.standard_normal(n))
    return y / np.std(y)


def _background(
    rng: np.random.Generator, n: int, fs: float, slope: float, theta_uv: float,
    knee: float = 0.5,
) -> np.ndarray:
    """Aperiodic brain noise: power falls as ``f ** slope``, scaled by its 4-8 Hz part.

    Below ``knee`` hertz the spectrum levels off, as it does in real recordings.
    """
    f = np.fft.rfftfreq(n, 1 / fs)
    gain = np.where(f >= 0.5, np.maximum(f, knee) ** (slope / 2), 0.0)
    spectrum = gain * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size))
    y = np.fft.irfft(spectrum, n)
    theta = np.fft.irfft(np.where((f >= 4) & (f < 8), spectrum, 0), n)
    return y * theta_uv / np.std(theta)


def make_sample(
    scenario: str, fs: float = 250.0, seconds: float = 40.0, n_channels: int = 4, seed: int = 7
) -> np.ndarray:
    """Return a ``(channels, samples)`` synthetic recording in microvolts.

    Raises:
        ValueError: If ``scenario`` is unknown.
    """
    if scenario not in SCENARIOS + SPECIAL:
        raise ValueError(f"Unknown scenario '{scenario}'.")
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs

    def rhythm(uv: float, lo: float, hi: float) -> np.ndarray:
        return uv * _noise(rng, n, fs, lo, hi)

    if scenario == "terminal":
        # Waking rhythm slows, surges briefly in gamma, then falls silent.
        awake = 1 / (1 + np.exp((t - 0.25 * seconds) / (0.02 * seconds)))
        fade = 1 / (1 + np.exp((t - 0.5 * seconds) / (0.03 * seconds)))
        surge = np.exp(-(((t - 0.52 * seconds) / (0.03 * seconds)) ** 2))
        core = fade * (
            awake * (_background(rng, n, fs, -1.4, 5) + rhythm(14, 9, 11))
            + (1 - awake) * _background(rng, n, fs, -2.7, 9)
        ) + 14 * surge * rhythm(1, 30, 42)
    elif scenario == "dream":
        # REM: low-voltage mixed theta with saw-tooth trains, no spindles.
        saw = signal.sawtooth(2 * np.pi * 3.2 * t, 0.7) * (np.sin(2 * np.pi * t / 13) > 0.8)
        core = _background(rng, n, fs, -2.2, 6, knee=2.5) + rhythm(4, 4.5, 7) + 4 * saw
    elif scenario == "sleep":
        core = _background(rng, n, fs, -3.2, 7, knee=1.0)
        for c in np.arange(4, seconds - 2, 7.5):
            core += 20 * np.exp(-(((t - c) / 0.45) ** 2)) * np.sin(2 * np.pi * 13.2 * t)
    elif scenario == "epilepsy":
        # 3 Hz spike-and-wave run between ordinary background.
        phase = (3.0 * t) % 1.0
        wave = np.sin(2 * np.pi * phase) + 1.1 * np.exp(-(((phase - 0.12) / 0.035) ** 2))
        run = (t > 0.35 * seconds) & (t < 0.75 * seconds)
        core = _background(rng, n, fs, -1.6, 6) + rhythm(9, 9, 11) + 130 * wave * run
    elif scenario == "anesthesia":
        # Burst suppression: regular bursts separated by silence.
        gate = (np.sin(2 * np.pi * t / 6.0) > 0.35).astype(float)
        gate = np.convolve(gate, np.ones(int(0.2 * fs)) / int(0.2 * fs), mode="same")
        core = gate * (_background(rng, n, fs, -2.6, 9) + rhythm(14, 9, 11))
    elif scenario == "meditation":
        core = _background(rng, n, fs, -1.6, 5) + rhythm(15, 9, 10.5) + rhythm(13, 5, 7)
    elif scenario == "cardiac":
        # The heart stops at 15% of the recording. About ten seconds later the waves slow
        # and shrink, and within thirty seconds the line is flat, without a gamma surge.
        stop = (0.15 + 0.03 * rng.random()) * seconds
        awake = 1 / (1 + np.exp((t - stop - 0.25 * seconds) / (0.015 * seconds)))
        fade = 1 / (1 + np.exp((t - stop - 0.42 * seconds) / (0.022 * seconds)))
        core = fade * (awake * (_background(rng, n, fs, -1.4, 6) + rhythm(9, 9, 11))
                       + (1 - awake) * _background(rng, n, fs, -3.0, 8))
    elif scenario == "tonic":
        # Fast tonic phase, then clonic spike-waves that slow down, then a slow aftermath.
        a, b, c = (np.array([0.18, 0.32, 0.76]) + 0.02 * rng.random(3)) * seconds
        rate = np.interp(t, [b, c], [3.6, 2.4])
        phase = np.cumsum(rate) / fs % 1.0
        clonic = np.sin(2 * np.pi * phase) + 1.2 * np.exp(-(((phase - 0.12) / 0.04) ** 2))
        core = (_background(rng, n, fs, -1.6, 6) + rhythm(8, 9, 11) * (t < a)
                + rhythm(45, 10, 14) * ((t >= a) & (t < b)) + 140 * clonic * ((t >= b) & (t < c))
                + _background(rng, n, fs, -2.2, 8) * (t >= c))
    elif scenario == "dmt":
        # Alpha and beta collapse at onset; at the peak, slow rhythms emerge in a diverse signal.
        on = (0.2 + 0.05 * rng.random()) * seconds
        rest = 1 / (1 + np.exp((t - on) / (0.02 * seconds)))
        peak = np.exp(-(((t - on - 0.3 * seconds) / (0.2 * seconds)) ** 2))
        core = (_background(rng, n, fs, -2.15, 6, knee=3.0) + rhythm(12, 9, 11) * rest
                + rhythm(6, 4.5, 7) * peak + rhythm(4, 2.5, 4) * peak + rhythm(1.5, 30, 45) * peak)
    elif scenario == "touch":
        # Resting rhythm that steps back each time the skin is stroked, and returns after it.
        gate = np.convolve((np.sin(2 * np.pi * t / 10 + 6 * rng.random()) > 0).astype(float),
                           np.ones(int(fs)) / int(fs), mode="same")
        core = (_background(rng, n, fs, -1.45, 5) + rhythm(15, 9, 11) * (1 - 0.7 * gate)
                + rhythm(4, 18, 26) * (1 - 0.5 * gate))
    elif scenario == "lucid":
        # REM with short fast episodes, as reported when a dreamer knows it is a dream.
        aware = (np.sin(2 * np.pi * t / 17 + 6 * rng.random()) > 0.3).astype(float)
        saw = signal.sawtooth(2 * np.pi * 3 * t, 0.7) * (np.sin(2 * np.pi * t / 11) > 0.8)
        core = (_background(rng, n, fs, -2.25, 6, knee=2.5) + rhythm(4, 4.5, 7) + 3 * saw
                + rhythm(2.2, 36, 42) * aware)
    elif scenario == "syncope":
        # Slow, flat, slow: the brain runs short of blood, falls silent, and comes back.
        mid = (0.45 + 0.05 * rng.random()) * seconds
        slow = np.exp(-(((t - mid) / (0.2 * seconds)) ** 4))
        flat = 1 - np.exp(-(((t - mid) / (0.09 * seconds)) ** 6))
        core = ((1 - slow) * (_background(rng, n, fs, -1.4, 5) + rhythm(14, 9, 11))
                + slow * flat * _background(rng, n, fs, -1.9, 9, knee=2.0)) * (0.04 + 0.96 * flat)
    elif scenario == "focal":
        # A temporal lobe seizure: rhythmic theta builds up, slows and lets go.
        a, b = (np.array([0.25, 0.75]) + 0.03 * rng.random(2)) * seconds
        grow = np.clip((t - a) / (0.3 * (b - a)), 0, 1) * (t >= a) * (t < b)
        phase = 2 * np.pi * np.cumsum(np.interp(t, [a, b], [6.4, 4.2])) / fs
        core = (_background(rng, n, fs, -1.6, 6) + rhythm(9, 9, 11) * (1 - 0.7 * grow)
                + 105 * grow * (np.sin(phase) + 0.35 * np.sin(2 * phase + 0.6)))
    elif scenario == "panic":
        # Alpha drops, fast waves rise, and overbreathing adds slow swings at the height.
        on = (0.25 + 0.06 * rng.random()) * seconds
        fear = 1 / (1 + np.exp(-(t - on) / (0.015 * seconds)))
        core = (_background(rng, n, fs, -1.35, 5) + rhythm(13, 9, 11) * (1 - 0.75 * fear)
                + rhythm(7, 18, 30) * fear + rhythm(3, 4, 6.5) * fear)
    elif scenario == "benzo":
        # The typical profile: more beta, less alpha, spindle-shaped fast activity.
        swell = 0.6 + 0.4 * np.sin(2 * np.pi * t / (6 + 3 * rng.random()))
        core = _background(rng, n, fs, -1.6, 5) + rhythm(5, 8.5, 10.5) + rhythm(9, 16, 24) * swell
    elif scenario == "caffeine":
        # Less alpha and slightly faster, less slow activity.
        core = _background(rng, n, fs, -1.25, 4) + rhythm(6, 10, 12) + rhythm(3.5, 18, 28)
    elif scenario == "lsd":
        # Broad loss of alpha and slow power; a varied, restless signal.
        turn = 0.5 + 0.5 * np.sin(2 * np.pi * t / (9 + 4 * rng.random()))
        core = (_background(rng, n, fs, -1.2, 4) + rhythm(4, 8, 12)
                + rhythm(3, 14, 30) * turn + rhythm(2.5, 30, 45) * (1 - turn))
    elif scenario == "weed":
        # Weaker theta, a soft alpha that comes and goes in long waves.
        drift = 0.75 + 0.25 * np.sin(2 * np.pi * t / (11 + 5 * rng.random()))
        core = (_background(rng, n, fs, -1.3, 3.2) + rhythm(9, 8.5, 11) * drift
                + rhythm(2.2, 14, 25))
    elif scenario == "weedend":
        # The same intoxicated rhythm; then the heart stops, the waves slow, shrink and end.
        stop = (0.25 + 0.04 * rng.random()) * seconds
        awake = 1 / (1 + np.exp((t - stop - 0.22 * seconds) / (0.015 * seconds)))
        fade = 1 / (1 + np.exp((t - stop - 0.37 * seconds) / (0.022 * seconds)))
        core = fade * (awake * (_background(rng, n, fs, -1.3, 4) + rhythm(9, 8.5, 11)
                                + rhythm(2.2, 14, 25))
                       + (1 - awake) * _background(rng, n, fs, -3.0, 8))
    elif scenario == "bleed":
        # The restless LSD signal; then one side loses its fast waves and slows for good.
        on = (0.5 + 0.06 * rng.random()) * seconds
        hurt = 1 / (1 + np.exp(-(t - on) / (0.02 * seconds)))
        core = (_background(rng, n, fs, -1.2, 4) + rhythm(4, 8, 12) + rhythm(3, 14, 30)
                + rhythm(2.5, 30, 45)) * (1 - 0.35 * hurt)
        slow = hurt * (rhythm(17, 0.8, 2.6) + rhythm(5, 4, 6.5))
        side = np.linspace(1.1, 0.05, n_channels)
        return np.vstack([core * (1 - 0.45 * w * hurt) + w * slow
                          + 1.5 * _background(rng, n, fs, -1.5, 1) for w in side])
    elif scenario == "ketamine":
        # Gamma bursts of a few seconds taking turns with slow waves.
        width = 4.1 + 0.8 * rng.random()
        on = (np.sin(2 * np.pi * t / width) > -0.1).astype(float)
        on = np.convolve(on, np.ones(int(0.3 * fs)) / int(0.3 * fs), mode="same")
        core = (_background(rng, n, fs, -2.3, 8, knee=2.2) * (1.1 - 0.35 * on)
                + rhythm(4, 4.5, 7.5) + rhythm(3.5, 28, 42) * on)
    elif scenario == "wound":
        # A sudden cut: alpha falls and gamma flares, then the resting rhythm creeps back.
        cut = (0.25 + 0.06 * rng.random()) * seconds
        pain = (t >= cut) * np.exp(-np.maximum(t - cut, 0) / (0.22 * seconds))
        core = (_background(rng, n, fs, -1.4, 5) + rhythm(14, 9, 11) * (1 - 0.85 * pain)
                + rhythm(6, 30, 45) * pain + rhythm(5, 4, 7) * pain)
    elif scenario == "burn":
        # Pain that does not let go: alpha stays down and gamma stays up, in waves.
        hit = (0.15 + 0.05 * rng.random()) * seconds
        pain = (t >= hit) * (0.8 + 0.2 * np.sin(2 * np.pi * t / 7))
        core = (_background(rng, n, fs, -1.35, 5) + rhythm(14, 9, 11) * (1 - 0.8 * pain)
                + rhythm(6, 32, 46) * pain + rhythm(4, 15, 25) * (1 - 0.5 * pain))
    elif scenario == "love":
        # No accepted signature exists. A free portrait: attention flares each time
        # someone comes to mind, over a warm resting rhythm.
        thought = np.zeros(n)
        for c in np.arange(4, seconds, 6.5) + 3 * rng.random():
            thought += np.exp(-(((t - c) / 1.3) ** 2))
        core = (_background(rng, n, fs, -1.45, 5) + rhythm(15, 9, 10.8) * (1 - 0.6 * thought)
                + rhythm(4, 14, 22) * (1 - 0.6 * thought) + rhythm(3, 5, 7) * thought)
    elif scenario == "pleasure":
        # Modelled on chills from music: theta swells as the pleasure peaks.
        peak = np.zeros(n)
        for c in (np.array([0.28, 0.55, 0.82]) + 0.05 * rng.random(3)) * seconds:
            peak += np.exp(-(((t - c) / 2.2) ** 2))
        core = (_background(rng, n, fs, -1.45, 5) + rhythm(12, 9, 11) * (1 - 0.4 * peak)
                + rhythm(8, 4.5, 7) * peak + rhythm(3, 18, 28) * peak)
    else:
        core = _background(rng, n, fs, -1.4, 5) + rhythm(14, 9, 11)

    own = 0.4 if scenario in ("terminal", "anesthesia", "cardiac", "syncope", "weedend") else 1.5
    gains = np.linspace(0.85, 1.15, n_channels)
    return np.vstack([g * core + own * _background(rng, n, fs, -1.5, 1) for g in gains])
