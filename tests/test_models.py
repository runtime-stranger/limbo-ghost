"""Tests for the AI models and ONNX export."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from limbo_ghost.models import (
    PHASE_LABELS,
    DenoisingAutoencoder,
    OnnxInferenceEngine,
    PhaseClassifier,
    corrupt_signal,
    export_model_to_onnx,
)


@pytest.fixture
def dae() -> DenoisingAutoencoder:
    """Return a small deterministic autoencoder."""
    return DenoisingAutoencoder(window_len=512, seed=7)


class TestAutoencoder:
    """Denoising autoencoder shapes and reconstruction."""

    def test_reconstruction_shape(self, dae: DenoisingAutoencoder) -> None:
        x: torch.Tensor = torch.randn(2, 1, 512)
        out: torch.Tensor = dae(x)
        assert out.shape == x.shape

    def test_corruption_keeps_shape(self) -> None:
        clean: torch.Tensor = torch.randn(3, 1, 512)
        noisy: torch.Tensor = corrupt_signal(clean, noise_std=0.4, drop_prob=0.05)
        assert noisy.shape == clean.shape

    def test_corruption_adds_noise(self) -> None:
        clean: torch.Tensor = torch.zeros(1, 1, 512)
        noisy: torch.Tensor = corrupt_signal(clean, noise_std=0.3, seed=1)
        assert float(noisy.var()) > 0.01

    def test_denoises_synthetic(self) -> None:
        model: DenoisingAutoencoder = DenoisingAutoencoder(window_len=512, seed=7)
        # Structured oscillatory windows (sine mixtures), as in real EEG,
        # so the autoencoder has signal structure to recover.
        n: int = 64
        fs: float = 250.0
        t: torch.Tensor = torch.arange(512) / fs
        rng: torch.Generator = torch.Generator().manual_seed(0)
        freqs: torch.Tensor = torch.rand(n, 1, generator=rng) * 25 + 5
        phases: torch.Tensor = torch.rand(n, 1, generator=rng) * 6.28
        clean: torch.Tensor = torch.sin(
            2 * torch.pi * freqs * t + phases
        ).unsqueeze(1)
        clean = clean + 0.3 * torch.sin(3 * torch.pi * freqs * t + phases).unsqueeze(1)
        noisy: torch.Tensor = corrupt_signal(clean, noise_std=0.5, drop_prob=0.05)

        opt: torch.optim.Adam = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion: torch.nn.MSELoss = torch.nn.MSELoss()
        model.train()
        for _ in range(12):
            opt.zero_grad()
            loss: torch.Tensor = criterion(model(noisy), clean)
            loss.backward()
            opt.step()

        model.eval()
        rec: torch.Tensor = model(noisy[:8])
        loss_after: float = float(criterion(rec, clean[:8]).item())
        # Baseline (predicting zeros) would be ~ mean(clean**2) ~ 0.55;
        # the trained model must clearly beat it.
        baseline: float = float(criterion(torch.zeros_like(clean[:8]), clean[:8]).item())
        assert loss_after < 0.5 * baseline

    def test_checkpoint_roundtrip(self, dae: DenoisingAutoencoder, tmp_path) -> None:
        path = tmp_path / "dae.pt"
        torch.save({"model_state": dae.state_dict()}, path)
        loaded = DenoisingAutoencoder.from_checkpoint(str(path), window_len=512)
        x: torch.Tensor = torch.randn(1, 1, 512)
        assert torch.allclose(dae(x), loaded(x), atol=1e-5)


class TestClassifier:
    """Phase classifier outputs."""

    def test_logits_shape(self) -> None:
        clf: PhaseClassifier = PhaseClassifier(window_len=512, n_features=6, seed=3)
        w: torch.Tensor = torch.randn(2, 1, 512)
        f: torch.Tensor = torch.randn(2, 6)
        logits: torch.Tensor = clf(w, f)
        assert logits.shape == (2, 4)

    def test_predict_phase_label_valid(self) -> None:
        clf: PhaseClassifier = PhaseClassifier(window_len=512, n_features=6, seed=3)
        w: torch.Tensor = torch.randn(1, 1, 512)
        f: torch.Tensor = torch.randn(1, 6)
        label, probs = clf.predict_phase(w, f)
        assert label in PHASE_LABELS
        assert probs.shape == (4,)
        assert torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-5)


class TestOnnx:
    """ONNX export and edge inference."""

    def test_export_and_inference(self, tmp_path) -> None:
        model: DenoisingAutoencoder = DenoisingAutoencoder(window_len=512, seed=0)
        path = export_model_to_onnx(model, str(tmp_path / "dae.onnx"), window_len=512)
        engine: OnnxInferenceEngine = OnnxInferenceEngine(path)
        x: np.ndarray = np.random.randn(1, 1, 512).astype(np.float32)
        out: np.ndarray = engine.reconstruct(x)
        assert out.shape == (1, 1, 512)
        assert np.all(np.isfinite(out))

    def test_latency_reported(self, tmp_path) -> None:
        model: DenoisingAutoencoder = DenoisingAutoencoder(window_len=512, seed=0)
        path = export_model_to_onnx(model, str(tmp_path / "dae2.onnx"), window_len=512)
        engine: OnnxInferenceEngine = OnnxInferenceEngine(path)
        x: np.ndarray = np.zeros((1, 1, 512), dtype=np.float32)
        _, latency_ms = engine.reconstruct_with_latency(x)
        assert latency_ms >= 0.0

    def test_bad_shape_rejected(self, tmp_path) -> None:
        model: DenoisingAutoencoder = DenoisingAutoencoder(window_len=512, seed=0)
        path = export_model_to_onnx(model, str(tmp_path / "dae3.onnx"), window_len=512)
        engine: OnnxInferenceEngine = OnnxInferenceEngine(path)
        with pytest.raises(ValueError):
            engine.reconstruct(np.zeros((2, 2, 512), dtype=np.float32))
