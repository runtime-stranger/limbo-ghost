"""Every recording must get its own complete report, film and 3D scene."""

from __future__ import annotations

import io
import re
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from limbo_ghost.backend.portrait import FILM_FORMS, STATE_FORM, measure, stamp
from limbo_ghost.backend.report import PROFILES, analyse_recording
from limbo_ghost.data.recording import open_recording
from limbo_ghost.data.scenario_samples import make_sample
from limbo_ghost.models.scenario import SCENARIOS

PAGE = (Path(__file__).resolve().parents[1] / "frontend" / "index.html").read_text("utf-8")


def report(data: np.ndarray, category: str = "auto") -> dict[str, Any]:
    """Analyse channels as an uploaded NPY file."""
    buf = io.BytesIO()
    np.save(buf, data)
    buf.seek(0)
    return analyse_recording(open_recording(buf, "x.npy", 250), "x.npy", "", category)


@pytest.fixture(scope="module")
def reports() -> dict[str, dict[str, Any]]:
    """Return two different recordings of every state."""
    return {f"{k}{n}": report(make_sample(k, seed=n)) for k in SCENARIOS for n in (1, 2)}


def assert_complete(body: dict[str, Any]) -> None:
    """Ten analyses, ten readings, eight chapters, nothing empty."""
    for part in ("analysis_items", "afterlife_predictions"):
        assert [x["id"] for x in body[part]] == list(range(1, 11))
        for x in body[part]:
            assert all(x[k].strip() for k in ("title_tr", "title_en", "text_tr", "text_en"))
    assert all(0 <= x["score"] <= 1 for x in body["afterlife_predictions"])
    assert all(x["value_tr"] and x["value_en"] for x in body["analysis_items"])
    scenes = body["story"]["scenes"]
    assert len(scenes) == 8
    assert all(x[k].strip() for x in scenes for k in ("title_tr", "text_tr", "title_en", "text_en"))
    text = str(body)
    assert "nan" not in re.findall(r"\bnan\b", text)


def test_every_recording_is_complete(reports: dict[str, dict[str, Any]]) -> None:
    for body in reports.values():
        assert_complete(body)
        assert "Nörolojik izlenim" in body["expert"]["plain_tr"]


@pytest.mark.parametrize("category", sorted(PROFILES))
def test_every_manual_choice_is_complete(category: str) -> None:
    body = report(make_sample("dream"), category)
    assert_complete(body)
    assert body["category"]["key"] == category


@pytest.mark.parametrize("kind", ["zeros", "faint", "noise", "mono", "short"])
def test_odd_recordings_are_complete(kind: str) -> None:
    rng = np.random.default_rng(0)
    assert_complete(report({
        "zeros": np.zeros((2, 5000)), "faint": rng.normal(0, 0.6, (2, 5000)),
        "noise": rng.normal(0, 20, (4, 10_000)), "mono": make_sample("sleep")[:1],
        "short": make_sample("normal")[:, :600],
    }[kind]))


def test_same_state_different_recording(reports: dict[str, dict[str, Any]]) -> None:
    for key in SCENARIOS:
        a, b = reports[f"{key}1"], reports[f"{key}2"]
        for part, fields in (("analysis_items", ("value_tr", "text_tr")),
                             ("afterlife_predictions", ("score", "text_tr"))):
            changed = sum(any(x[f] != y[f] for f in fields)
                          for x, y in zip(a[part], b[part], strict=True))
            assert changed >= 3, (key, part, changed)
        film = [[x["text_tr"] for x in r["story"]["scenes"]] for r in (a, b)]
        assert sum(x != y for x, y in zip(*film, strict=True)) >= 2, key
        assert a["preview_channel"] != b["preview_channel"]


def test_states_get_different_films(reports: dict[str, dict[str, Any]]) -> None:
    films = {k: reports[f"{k}1"]["story"]["scenes"] for k in SCENARIOS}
    shapes = {k: tuple(x["form"].replace("scenario", STATE_FORM[k]) for x in v)
              for k, v in films.items()}
    assert len(set(shapes.values())) == len(SCENARIOS)
    for a, b in pairwise(SCENARIOS):
        assert sum(x["text_tr"] != y["text_tr"]
                   for x, y in zip(films[a], films[b], strict=True)) >= 7


def test_the_page_can_draw_every_shape(reports: dict[str, dict[str, Any]]) -> None:
    block = PAGE[PAGE.index("const FORMS={"):]
    known = set(re.findall(r"(\w+):\{", block[: block.index("};")])) | {"brain", "trace"}
    used = {f for forms in FILM_FORMS.values() for f in forms} | set(STATE_FORM.values())
    used |= {x["form"] for r in reports.values() for x in r["story"]["scenes"]}
    assert {f for f in used if f != "scenario" and not f.startswith("reading:")} <= known
    for key, form in STATE_FORM.items():
        assert re.search(rf"{key}:\['#\w+','#\w+','{form}'\]", PAGE), key


def test_measured_moments() -> None:
    t = np.arange(0, 20, 1 / 250)
    x = 20 * np.sin(2 * np.pi * 6 * t)[None, :]
    x[:, 7 * 250: 8 * 250] *= 4
    x[:, 15 * 250:] *= 0.01
    seal = measure(x, 250, 100, {"delta": 0.1, "theta": 0.8})
    assert seal["peak_s"] == 107
    assert seal["last_s"] == 115
    assert seal["rate"] == pytest.approx(6, abs=0.6)
    assert [stamp(5), stamp(107), stamp(3725)] == ["0:05", "1:47", "1:02:05"]
