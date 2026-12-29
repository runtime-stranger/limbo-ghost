"""Different recordings must not repeat each other's sentences or films."""

from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from limbo_ghost.backend.journeys import SPECIAL_STORIES, WORLDS
from limbo_ghost.backend.report import analyse_sample
from limbo_ghost.data.scenario_samples import SPECIAL
from limbo_ghost.models.scenario import SCENARIOS

LISTS = ("analysis_items", "afterlife_predictions", "quantum_predictions")
STATE = {"cardiac": "terminal", "weedend": "terminal",
         "tonic": "epilepsy", "dmt": "dream", "touch": "normal",
         "lucid": "dream", "syncope": "normal", "focal": "epilepsy", "ketamine": "dream"}
STATE |= dict.fromkeys(("panic", "benzo", "caffeine", "lsd", "wound", "burn", "love", "pleasure",
                         "bleed", "weed"),
                       "normal")


@pytest.mark.parametrize("scenario", SCENARIOS + SPECIAL)
def test_every_seed_is_another_story(scenario: str) -> None:
    runs = [analyse_sample(scenario, seed=s) for s in range(1, 6)]
    for part in LISTS:
        for a, b in combinations(runs, 2):
            same = sum(x["text_tr"] == y["text_tr"] for x, y in zip(a[part], b[part], strict=True))
            assert same <= 4, (part, same)
    films = [" ".join(x["text_tr"] for x in r["story"]["scenes"]) for r in runs]
    assert len(set(films)) == len(films)
    for r in runs:
        assert r["category"]["key"] == STATE.get(scenario, scenario)
        assert [x["id"] for x in r["quantum_predictions"]] == list(range(1, 11))
        assert all(0 <= x["score"] <= 1 for x in r["quantum_predictions"])
        texts = [x[f"text_{lang}"] for part in LISTS for x in r[part] for lang in ("tr", "en")]
        assert max(Counter(texts).values()) == 1
        assert bool(r["context"]) == (scenario in SPECIAL)


def test_same_recording_same_story() -> None:
    assert analyse_sample("dmt", seed=3) == analyse_sample("dmt", seed=3)


def test_worlds_are_complete() -> None:
    worlds = [*WORLDS, *(w for s in SPECIAL_STORIES.values() for w in s["worlds"])]
    for w in worlds:
        assert len(w["forms"]) == 5
        assert len(w["titles"]) == 3
        assert len(w["lines"]) in (4, 5)
        assert all(tr and en for tr, en in (*w["titles"], *w["lines"]))


def test_the_page_has_every_film_set() -> None:
    page = (Path(__file__).resolve().parents[1] / "frontend" / "index.html").read_text("utf-8")
    known = set(re.findall(r"^  (?:function )?(\w+)\(c,W,H,q", page, re.M))
    forms = set(re.findall(r"^  (\w+):\(\)=>", page, re.M)) | {"dissolve"}
    worlds = [*WORLDS, *(w for s in SPECIAL_STORIES.values() for w in s["worlds"])]
    assert {w["set"] for w in worlds} <= known
    assert {f for w in worlds for f in w["forms"]} <= forms
    assert set(SPECIAL) == set(SPECIAL_STORIES)
