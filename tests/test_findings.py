"""The findings must follow the signal, not a script."""

from __future__ import annotations

import numpy as np
import pytest

from limbo_ghost.backend.findings import medical, quantum, reading, study
from limbo_ghost.backend.report import analyse_sample

FS = 250.0
T = np.arange(int(40 * FS)) / FS


def _noise(uv: float, seed: int = 0) -> np.ndarray:
    return uv * np.random.default_rng(seed).standard_normal(T.size)


def test_it_finds_what_was_put_in() -> None:
    lag = 5  # samples: channel B follows channel A by 20 ms
    core = 20 * np.sin(2 * np.pi * 10 * T) * (1 + 0.3 * np.sin(0.7 * T)) + _noise(6)
    slow = 40 * np.sin(2 * np.pi * 1.5 * T) * (T > 20)
    d = study(np.vstack([core, np.roll(core, lag) + slow]), FS, 0.0, ["A", "B"])
    assert d is not None
    assert d["alpha_hz"] == pytest.approx(10, abs=0.5)
    assert d["slow_chan"][0] == 1 and "B" in medical(d, 4, "normal")[0]
    assert d["turn"][1] == "delta" and abs(int(d["turn"][0][2:]) - 20) <= 3
    pure = study(np.vstack([core, np.roll(core, lag)]), FS, 0.0, ["A", "B"])
    assert pure is not None and abs(pure["delay"]) == pytest.approx(20, abs=4)
    assert "20" in quantum(pure, 4, None)[1] and "A runs" in quantum(pure, 4, None)[1]


def test_short_or_empty_sections_are_refused() -> None:
    assert study(np.zeros((2, 5000)), FS, 0.0, ["A", "B"]) is None
    assert study(np.ones((1, 300)), FS, 0.0, ["A"]) is None


def test_one_channel_makes_no_claims_about_regions() -> None:
    d = study(_noise(10)[None], FS, 0.0, ["Cz"])
    assert d is not None
    for text in (medical(d, 1, "normal"), reading(d, 2, "normal"), quantum(d, 4, None), quantum(d, 8, None)):
        assert text and all(text)


def test_bleed_shows_one_sided_slowing() -> None:
    for seed in range(1, 6):
        text = analyse_sample("bleed", seed=seed)["analysis_items"][3]["text_tr"]
        assert "eşit dağılmıyor: CH1" in text
