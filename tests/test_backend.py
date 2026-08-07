"""Integration tests for the FastAPI backend (auth, HTTP, WebSocket)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from limbo_ghost.backend import create_app
from limbo_ghost.utils import Settings


@pytest.fixture
def client() -> TestClient:
    """Return an app with API-key auth enabled and no ONNX model."""
    app = create_app(Settings(api_key="test-key", model_path=None))
    return TestClient(app)


class TestHttpEndpoints:
    """REST API authentication and validation."""

    def test_health_ok(self, client: TestClient) -> None:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["channels"] == 8

    def test_features_requires_key(self, client: TestClient) -> None:
        payload: dict = {"waveform": [[0.0] * 250] * 8, "fs": 250}
        r = client.post("/api/features", json=payload)
        assert r.status_code == 401

    def test_features_wrong_key(self, client: TestClient) -> None:
        payload: dict = {"waveform": [[0.0] * 250] * 8, "fs": 250}
        r = client.post(
            "/api/features", json=payload, headers={"X-API-Key": "bad"}
        )
        assert r.status_code == 401

    def test_features_valid(self, client: TestClient) -> None:
        t: np.ndarray = np.arange(250) / 250.0
        sig: list[float] = (np.sin(2 * np.pi * 10 * t)).tolist()
        payload: dict = {"waveform": [sig] * 8, "fs": 250}
        r = client.post(
            "/api/features", json=payload, headers={"X-API-Key": "test-key"}
        )
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["spectral_entropy"] <= 1.0
        assert "band_powers" in body

    def test_features_rejects_malformed(self, client: TestClient) -> None:
        payload: dict = {"waveform": [[0.0, 1.0], [0.0]], "fs": 250}
        r = client.post(
            "/api/features", json=payload, headers={"X-API-Key": "test-key"}
        )
        assert r.status_code == 422

    def test_reconstruct_unavailable(self, client: TestClient) -> None:
        payload: dict = {"waveform": [[0.0] * 512], "fs": 250}
        r = client.post(
            "/api/reconstruct", json=payload, headers={"X-API-Key": "test-key"}
        )
        assert r.status_code == 503


class TestWebSocket:
    """WebSocket streaming + authentication."""

    def test_stream_frames(self, client: TestClient) -> None:
        with client.websocket_connect(
            "/ws/eeg-stream", headers={"X-API-Key": "test-key"}
        ) as ws:
            ws.send_json(
                {
                    "config": {
                        "window_s": 1.0,
                        "chunk_s": 0.5,
                        "stream_duration_s": 1.5,
                    }
                }
            )
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert "RESEARCH" in ready["notice"]
            frames = [ws.receive_json() for _ in range(3)]
            for f in frames:
                assert f["type"] == "frame"
                assert "spectral_entropy" in f
                assert "collapse_index" in f
                assert "phase" in f

    def test_message_auth_fallback(self, client: TestClient) -> None:
        with client.websocket_connect("/ws/eeg-stream") as ws:
            ws.send_json(
                {
                    "auth": "test-key",
                    "config": {
                        "window_s": 1.0,
                        "chunk_s": 0.5,
                        "stream_duration_s": 1.5,
                    },
                }
            )
            ready = ws.receive_json()
            assert ready["type"] == "ready"

    def test_deidentifies_metadata(self, client: TestClient) -> None:
        with client.websocket_connect(
            "/ws/eeg-stream", headers={"X-API-Key": "test-key"}
        ) as ws:
            ws.send_json(
                {
                    "meta": {"subject_metadata": {"name": "John Doe", "mrn": "123456"}},
                    "config": {
                        "window_s": 1.0,
                        "chunk_s": 0.5,
                        "stream_duration_s": 1.5,
                    },
                }
            )
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            frame = ws.receive_json()
            payload: str = json.dumps(frame)
            assert "John" not in payload
            assert "123456" not in payload

    def test_bad_key_rejected(self, client: TestClient) -> None:
        with client.websocket_connect("/ws/eeg-stream") as ws:
            ws.send_json({"auth": "wrong-key"})
            with pytest.raises(Exception) as exc_info:
                ws.receive_json()
            assert exc_info.value is not None
