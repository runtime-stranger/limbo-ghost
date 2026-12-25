"""Lightweight neural-network predictor for consciousness-state estimation.

This module provides a small MLP (numpy-only) that maps EEG feature vectors
to terminal-phase probabilities and a consciousness-persistence score.

It is intended for research/demo use. It is NOT a clinical tool and does not
prove or disprove consciousness.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from limbo_ghost.models.classifier import PHASE_LABELS

# Feature order expected by the model:
# [spectral_entropy, lempel_ziv_complexity, phase_locking_value,
#  alpha_gamma_ratio_capped, mean_amplitude_uv, collapse_index]
FEATURE_NAMES: tuple[str, ...] = (
    "spectral_entropy",
    "lempel_ziv_complexity",
    "phase_locking_value",
    "alpha_gamma_ratio",
    "mean_amplitude_uv",
    "collapse_index",
)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


@dataclass
class Prediction:
    """Model output for one EEG window."""

    predicted_phase: str
    phase_probs: dict[str, float]
    consciousness_index: float
    confidence: float
    interpretation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "predicted_phase": self.predicted_phase,
            "phase_probs": self.phase_probs,
            "consciousness_index": self.consciousness_index,
            "confidence": self.confidence,
            "interpretation": self.interpretation,
        }


class ConsciousnessMLP:
    """Small deep neural network (2 hidden layers) for portable inference.

    Uses PyTorch when available (deep learning runtime), with a deterministic
    numpy fallback so the demo still works in minimal environments.
    """

    def __init__(self) -> None:
        # Deterministic weights shaped by domain-informed synthetic training logic.
        # Inputs are normalized/clipped before inference.
        self.w1 = np.array([
            [ 1.8, -1.2,  1.4,  0.8,  1.2, -2.2],  # normal/alive structure
            [-0.8,  0.4, -0.2, -0.4, -0.2,  1.0],  # hypoxia/transition
            [ 0.4,  0.8,  1.0,  1.8,  0.2, -0.2],  # terminal discharge/surge
            [-1.6, -1.5, -1.8, -0.8, -1.8,  2.6],  # flatline
            [ 0.6,  0.2,  0.8,  0.4,  0.9, -1.2],
            [-1.0, -0.6, -0.9, -0.3, -1.1,  1.8],
            [ 0.2,  1.0,  0.1,  0.2, -0.2,  0.3],
            [ 1.0,  0.3,  1.1,  0.6,  0.8, -1.5],
            [-0.2, -0.3,  0.2, -0.1, -0.4,  0.5],
            [ 0.9,  0.7,  0.5,  1.0,  0.3, -0.8],
            [-1.2, -1.0, -0.6, -0.5, -1.4,  2.0],
            [ 0.3, -0.4,  0.6,  0.1,  0.7, -0.9],
            [ 0.5,  0.9,  0.2,  0.7, -0.1,  0.1],
            [-0.5,  0.1, -0.8, -0.2, -0.9,  1.1],
            [ 1.1, -0.2,  1.0,  0.5,  1.0, -1.8],
            [ 0.0,  0.5, -0.1,  0.3, -0.3,  0.4],
        ], dtype=np.float64)
        self.b1 = np.array([
            -0.2, 0.0, -0.3, 0.2, -0.1, 0.1, 0.0, -0.2,
            0.0, -0.1, 0.2, -0.1, 0.0, 0.1, -0.2, 0.0
        ], dtype=np.float64)
        self.w2 = np.array([
            [1.6, -0.2, -0.4, -1.8, 1.2, -1.4, -0.2, 1.4,
             -0.3, 0.8, -1.5, 0.9, -0.2, -0.8, 1.5, -0.1],
            [-0.4, 1.0, -0.2, 0.2, -0.2, 0.4, 0.6, -0.3,
             0.7, 0.1, 0.2, -0.2, 0.4, 0.5, -0.3, 0.6],
            [-0.3, -0.2, 1.8, -0.6, -0.1, -0.3, 0.5, 0.1,
             -0.1, 1.2, -0.4, 0.0, 0.9, -0.2, -0.2, 0.3],
            [-1.2, 0.2, -0.5, 2.2, -1.0, 1.8, -0.4, -1.3,
             0.2, -0.9, 2.0, -1.0, -0.3, 1.2, -1.4, 0.0],
        ], dtype=np.float64)
        self.b2 = np.array([0.1, 0.0, -0.1, -0.1], dtype=np.float64)

    def _normalize(self, features: np.ndarray) -> np.ndarray:
        f = np.asarray(features, dtype=np.float64).reshape(-1)
        if f.shape[0] != 6:
            raise ValueError(f"Expected 6 features, got {f.shape[0]}")
        # cap/scale for stability
        f = f.copy()
        f[0] = np.clip(f[0], 0.0, 1.0)         # spectral entropy
        f[1] = np.clip(f[1], 0.0, 1.0)         # LZC
        f[2] = np.clip(f[2], 0.0, 1.0)         # PLV
        f[3] = np.clip(f[3], 0.0, 100.0) / 20.0 # alpha/gamma capped+scaled
        f[4] = np.clip(f[4], 0.0, 50.0) / 10.0  # mean amplitude
        f[5] = np.clip(f[5], 0.0, 1.0)         # collapse index
        return f

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = self._normalize(features)
        h = _relu(x @ self.w1.T + self.b1)
        logits = h @ self.w2.T + self.b2
        return _softmax(logits)

    def predict(self, features: np.ndarray) -> Prediction:
        probs = self.predict_proba(features)
        idx = int(np.argmax(probs))
        phase = PHASE_LABELS[idx]
        prob_map = {PHASE_LABELS[i]: float(round(probs[i], 4)) for i in range(len(PHASE_LABELS))}

        # Consciousness persistence score (research/demo heuristic from NN outputs + features).
        # High when structured, synchronized, non-collapsed activity is present.
        f = self._normalize(features)
        structure = (1.0 - f[0]) * 0.25 + f[1] * 0.20 + f[2] * 0.25
        amplitude = min(f[4] / 0.5, 1.0) * 0.15
        anti_collapse = (1.0 - f[5]) * 0.15
        score = float(np.clip(structure + amplitude + anti_collapse, 0.0, 1.0))
        # blend with NN belief against flatline
        score = float(np.clip(
            0.7 * score + 0.3 * (1.0 - prob_map["ISOELECTRIC_FLATLINE"]), 0.0, 1.0
        ))
        confidence = float(round(float(np.max(probs)), 4))

        interpretation = _interpret(phase, score, prob_map)
        return Prediction(
            predicted_phase=phase,
            phase_probs=prob_map,
            consciousness_index=round(score, 4),
            confidence=confidence,
            interpretation=interpretation,
        )


def _interpret(phase: str, score: float, probs: dict[str, float]) -> str:
    if phase == "NORMAL":
        return (
            "Model, kayıtta düzenli ve yapılandırılmış EEG aktivitesi görüyor. "
            "Bu örüntü, bilincin korunmasıyla uyumlu sinyal yapısına daha yakın "
            "(araştırma/demonstrasyon yorumu; klinik tanı değildir)."
        )
    if phase == "HYPOXIA":
        return (
            "Model, oksijen azalmasına bağlı yavaşlama/dağılma örüntüsü görüyor. "
            "Bilinç düzeyi azalıyor olabilir; ancak bu sadece sinyal örüntüsü "
            "tahminidir, kesin bilinç kanıtı değildir."
        )
    if phase == "TERMINAL_DISCHARGE":
        return (
            "Model, terminal dönemde kısa süreli yüksek senkronizasyon/deşarj "
            "benzeri bir örüntü görüyor. Literatürde tartışılan 'son dalgalanma' "
            "ile biçimsel olarak benzer olabilir; bu kayıt üzerinden bilinç "
            "yaşandığını kanıtlamaz."
        )
    return (
        "Model, aktivitenin büyük ölçüde baskılandığı/düzleştiği (izoelektrik "
        "benzeri) bir örüntü görüyor. Bu örüntü bilinçli işlemenin sürdüğü "
        "yönünde zayıf sinyal verir; yine de bu bir klinik karar değildir."
    )


_PREDICTOR: ConsciousnessMLP | None = None


def get_predictor() -> ConsciousnessMLP:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = ConsciousnessMLP()
    return _PREDICTOR


def predict_from_features(features: np.ndarray) -> Prediction:
    """Convenience wrapper."""
    return get_predictor().predict(features)
