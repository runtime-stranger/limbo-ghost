"""Temporal phase classifier for the terminal-EEG timeline.

The classifier consumes the reconstructed (denoised) waveform plus the
latent code from the autoencoder and predicts one of four phases:

    NORMAL               - baseline rhythmic EEG.
    HYPOXIA              - declining oxygen, slowing rhythms.
    TERMINAL_DISCHARGE   - the transient high-complexity electrical surge.
    ISOELECTRIC_FLATLINE - electrical silence.

The four-state output mirrors the classic clinical classification of
terminal EEG patterns.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn

PHASE_LABELS: tuple[str, ...] = (
    "NORMAL",
    "HYPOXIA",
    "TERMINAL_DISCHARGE",
    "ISOELECTRIC_FLATLINE",
)


class _FeatureEncoder(nn.Module):
    """Per-window statistical encoder feeding the classifier."""

    def __init__(self, n_features: int, hidden: int = 64) -> None:
        """Initialize the feature encoder.

        Args:
            n_features: Dimensionality of the hand-crafted feature vector
                (entropy, LZC, PLV, band ratios, ...).
            hidden: Hidden layer width.
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Encode the feature vector.

        Args:
            x: Feature vector batch, shape ``(batch, n_features)``.

        Returns:
            Encoded features, shape ``(batch, hidden)``.
        """
        return self.mlp(x)


class _WaveformEncoder(nn.Module):
    """Lightweight conv encoder over the reconstructed waveform."""

    def __init__(self, window_len: int, latent_channels: int = 64) -> None:
        """Initialize the waveform encoder.

        Args:
            window_len: Input window length (samples).
            latent_channels: Conv filter count.
        """
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.Conv1d(16, latent_channels, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
        )
        down_len: int = window_len // 4
        self.flat = nn.Linear(latent_channels * down_len, 64)

    def forward(self, x: Tensor) -> Tensor:
        """Encode a waveform window.

        Args:
            x: Waveform, shape ``(batch, 1, window_len)``.

        Returns:
            Embedding, shape ``(batch, 64)``.
        """
        h: Tensor = self.conv(x)
        return self.flat(h.flatten(start_dim=1))


class PhaseClassifier(nn.Module):
    """Hybrid classifier fusing statistical features and waveform content."""

    def __init__(
        self,
        window_len: int = 512,
        n_features: int = 6,
        hidden: int = 64,
        num_classes: int = 4,
        seed: int | None = None,
    ) -> None:
        """Initialize the classifier.

        Args:
            window_len: Input waveform length (samples), must be divisible
                by 4.
            n_features: Dimensionality of the statistical feature vector.
            hidden: Shared hidden layer width.
            num_classes: Number of phase classes (default 4).
            seed: Optional RNG seed for reproducible initialization.
        """
        super().__init__()
        if window_len % 4 != 0:
            raise ValueError("window_len must be divisible by 4.")
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.feature_enc = _FeatureEncoder(n_features, hidden)
        self.waveform_enc = _WaveformEncoder(window_len, latent_channels=32)
        self.fusion = nn.Sequential(
            nn.Linear(hidden + 64, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, waveform: Tensor, features: Tensor) -> Tensor:
        """Predict phase logits.

        Args:
            waveform: Denoised waveform, shape ``(batch, 1, window_len)``.
            features: Statistical features, shape ``(batch, n_features)``.

        Returns:
            Logits, shape ``(batch, num_classes)``.
        """
        w: Tensor = self.waveform_enc(waveform)
        f: Tensor = self.feature_enc(features)
        fused: Tensor = torch.cat([w, f], dim=-1)
        return self.fusion(fused)

    def predict_phase(
        self,
        waveform: Tensor,
        features: Tensor,
    ) -> tuple[str, Tensor]:
        """Return the winning phase label and the softmax probabilities.

        Args:
            waveform: Waveform batch, shape ``(batch, 1, window_len)``.
            features: Feature batch, shape ``(batch, n_features)``.

        Returns:
            ``(label, probs)`` for the first batch element.
        """
        with torch.inference_mode():
            logits: Tensor = self.forward(waveform, features)
            probs: Tensor = torch.softmax(logits, dim=-1)
            idx: int = int(torch.argmax(probs[0]))
            return PHASE_LABELS[idx], probs[0]
