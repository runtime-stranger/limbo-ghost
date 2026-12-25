"""Tests for signal-based scenario recognition and the upload/demo API."""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from limbo_ghost.backend import create_app
from limbo_ghost.data.lsl_stream import TerminalEegGenerator
from limbo_ghost.data.scenario_samples import make_sample
from limbo_ghost.models.scenario import SCENARIOS, classify_scenario
from limbo_ghost.utils import Settings


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return an open demo app without an ONNX model."""
    return TestClient(create_app(Settings(model_path=None)))


def _csv(data: np.ndarray) -> bytes:
    buf = io.StringIO()
    np.savetxt(buf, data.T, delimiter=",", fmt="%.8g")
    return buf.getvalue().encode()


def _upload(client: TestClient, data: np.ndarray, name: str = "kayit.csv", **form: str) -> dict:
    r = client.post("/api/analyze-upload", files={"file": (name, _csv(data))}, data=form)
    assert r.status_code == 200, r.text
    return r.json()


class TestClassifier:
    """The signal decides, across seeds, sampling rates and units."""

    @pytest.mark.parametrize("scenario", SCENARIOS)
    @pytest.mark.parametrize("fs", [100.0, 250.0, 512.0])
    def test_recognises_samples(self, scenario: str, fs: float) -> None:
        for seed in (1, 2):
            data = make_sample(scenario, fs=fs, seed=seed)
            assert classify_scenario(data, fs)["key"] == scenario
            assert classify_scenario(data * 1e-6, fs)["key"] == scenario

    def test_project_simulator_is_terminal(self) -> None:
        for seed in range(4):
            gen = TerminalEegGenerator(seed=seed)
            phases = [(0, 12), (12, 10), (22, 6), (28, 8)]
            data = np.hstack([gen.generate_window(t, s)[0] for t, s in phases])
            assert classify_scenario(data, 250.0)["key"] == "terminal"

    def test_noise_is_undecided(self) -> None:
        noise = 20 * np.random.default_rng(0).standard_normal((4, 10_000))
        assert classify_scenario(noise, 250.0)["key"] == "other"

    def test_flatline_is_terminal(self) -> None:
        faint = 0.6 * np.random.default_rng(0).standard_normal((2, 5000))
        assert classify_scenario(faint, 250.0, known_unit=True)["key"] == "terminal"

    def test_exact_zeros_are_not_death(self) -> None:
        """An unplugged amplifier writes zeros; a silent brain still has noise."""
        assert classify_scenario(np.zeros((2, 5000)), 250.0)["key"] == "other"

    def test_unknown_sample(self) -> None:
        with pytest.raises(ValueError, match="Unknown scenario"):
            make_sample("nope")


class TestApi:
    """Upload and demo endpoints return a complete, scenario-specific report."""

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_demo(self, client: TestClient, scenario: str) -> None:
        body = client.get(f"/api/demo/{scenario}").json()
        assert body["category"]["key"] == scenario
        assert body["category"]["source"] == "signal"
        assert len(body["analysis_items"]) == len(body["afterlife_predictions"]) == 10
        assert len(body["story"]["scenes"]) == 8
        assert body["expert"]["neuro_tr"] and body["expert"]["soul_en"]
        assert body["scenario"]["timeline"]
        assert body["verdict"]["death"] == ("yes" if scenario == "terminal" else "no")
        assert (body["prediction"]["predicted_phase"] != "NORMAL") == (scenario == "terminal")

    def test_film_differs_per_recording(self, client: TestClient) -> None:
        """Two recordings of the same scenario get their own measured film."""
        reports = [_upload(client, make_sample("terminal", seed=k)) for k in (1, 2)]
        films = [[s["text_tr"] for s in r["story"]["scenes"]] for r in reports]
        assert films[0] != films[1]
        assert "noktasında iz değişiyor" in films[0][4]  # noqa: RUF001

    def test_demo_unknown(self, client: TestClient) -> None:
        assert client.get("/api/demo/nope").status_code == 404

    def test_title_cannot_outvote_signal(self, client: TestClient) -> None:
        body = _upload(client, make_sample("dream"), name="kalp_durmasi_olum.csv")
        assert body["category"]["key"] == "dream"
        assert body["category"]["title_conflict"] == "terminal"

    def test_manual_choice_wins(self, client: TestClient) -> None:
        body = _upload(client, make_sample("dream"), category="sleep")
        assert body["category"]["key"] == "sleep"
        assert body["category"]["source"] == "manual"

    def test_mono_100hz(self, client: TestClient) -> None:
        body = _upload(client, make_sample("sleep", fs=100.0)[:1], fs_hint="100")
        assert body["category"]["key"] == "sleep"
        assert body["n_channels"] == 1

    @pytest.mark.parametrize(
        ("name", "content"), [("a.xyz", b"1,2"), ("a.csv", b""), ("a.edf", b"broken")]
    )
    def test_bad_files(self, client: TestClient, name: str, content: bytes) -> None:
        r = client.post("/api/analyze-upload", files={"file": (name, content)})
        assert r.status_code == 400
