"""1D convolutional denoising autoencoder for EEG waveform reconstruction.

Architecture (encoder -> latent -> decoder):
    Conv1d(1->16, k=11)  -> Conv1d(16->32, k=9, s=2) -> Conv1d(32->64, k=7, s=2)
    -> latent (64, L/4) -> ConvTranspose1d(64->32, k=7, s=2)
    -> ConvTranspose1d(32->16, k=9, s=2) -> Conv1d(16->1, k=11)

The bottleneck forces the network to learn the *structured* component of
the input while discarding channel noise — the same inductive bias used in
black-box flight-data recovery, where the estimator must not memorize the
corruption pattern.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


class _Encoder(nn.Module):
    """Downsampling convolutional encoder."""

    def __init__(self, input_channels: int = 1, latent_channels: int = 64) -> None:
        """Initialize the encoder stack.

        Args:
            input_channels: Number of input channels (1 for a single EEG
                waveform window).
            latent_channels: Dimensionality of the bottleneck feature maps.
        """
        super().__init__()
        self.stack = nn.Sequential(
            nn.Conv1d(input_channels, 16, kernel_size=11, padding=5),
            nn.LeakyReLU(0.2),
            nn.Conv1d(16, 32, kernel_size=9, stride=2, padding=4),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, latent_channels, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Encode the input waveform.

        Args:
            x: Input tensor, shape ``(batch, 1, window_len)``.

        Returns:
            Latent tensor, shape ``(batch, latent_channels, window_len/4)``.
        """
        return self.stack(x)


class _Decoder(nn.Module):
    """Upsampling transposed-convolution decoder."""

    def __init__(self, latent_channels: int = 64, output_channels: int = 1) -> None:
        """Initialize the decoder stack.

        Args:
            latent_channels: Latent dimensionality (must match encoder).
            output_channels: Reconstruction channels (1 for a single EEG).
        """
        super().__init__()
        self.stack = nn.Sequential(
            nn.ConvTranspose1d(
                latent_channels, 32, kernel_size=7, stride=2, padding=3, output_padding=1
            ),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(
                32, 16, kernel_size=9, stride=2, padding=4, output_padding=1
            ),
            nn.LeakyReLU(0.2),
            nn.Conv1d(16, output_channels, kernel_size=11, padding=5),
        )

    def forward(self, z: Tensor) -> Tensor:
        """Decode the latent back into waveform space.

        Args:
            z: Latent tensor, shape ``(batch, latent_channels, L/4)``.

        Returns:
            Reconstructed waveform, shape ``(batch, output_channels, L)``.
        """
        return self.stack(z)


class DenoisingAutoencoder(nn.Module):
    """Full encoder-decoder denoising autoencoder.

    Loss is mean-squared error between the reconstruction and the clean
    target; the input during training is the corrupted version of the same
    window.
    """

    def __init__(
        self,
        window_len: int = 512,
        latent_channels: int = 64,
        seed: int | None = None,
    ) -> None:
        """Initialize the autoencoder.

        Args:
            window_len: Input window length (samples). Must be divisible
                by 4 to keep decoder output aligned.
            latent_channels: Bottleneck dimensionality.
            seed: Optional RNG seed for reproducible weight initialization.
        """
        super().__init__()
        if window_len % 4 != 0:
            raise ValueError("window_len must be divisible by 4.")
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.window_len: int = window_len
        self.encoder = _Encoder(1, latent_channels)
        self.decoder = _Decoder(latent_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Reconstruct a denoised waveform.

        Args:
            x: Corrupted waveform, shape ``(batch, 1, window_len)``.

        Returns:
            Denoised waveform, shape ``(batch, 1, window_len)``.
        """
        z: Tensor = self.encoder(x)
        return self.decoder(z)

    def encode(self, x: Tensor) -> Tensor:
        """Return the latent representation of a waveform.

        Args:
            x: Corrupted waveform, shape ``(batch, 1, window_len)``.

        Returns:
            Latent codes, shape ``(batch, latent_channels, window_len/4)``.
        """
        return self.encoder(x)

    @classmethod
    def from_checkpoint(cls, path: str, **kwargs) -> DenoisingAutoencoder:
        """Load a model from a saved state dict.

        Args:
            path: Path to a ``.pt`` checkpoint produced by
                :meth:`torch.save`.
            **kwargs: Constructor overrides (e.g. ``window_len``).

        Returns:
            A model whose weights match the checkpoint.
        """
        state: dict = torch.load(path, map_location="cpu")
        model = cls(**kwargs)
        model.load_state_dict(state["model_state"])
        model.eval()
        return model


def corrupt_signal(
    clean: Tensor,
    noise_std: float = 0.3,
    drop_prob: float = 0.05,
    seed: int | None = None,
) -> Tensor:
    """Apply controlled corruption to a clean waveform for DAE training.

    Args:
        clean: Clean waveform, shape ``(batch, 1, window_len)``.
        noise_std: Std-dev of additive Gaussian noise (relative to signal
            scale normalization).
        drop_prob: Probability of zeroing a sample (dropout artifact,
            e.g. a severed electrode channel).
        seed: Optional RNG seed for deterministic augmentation.

    Returns:
        Corrupted waveform of identical shape.
    """
    generator: torch.Generator | None = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
    noisy: Tensor = clean + noise_std * torch.randn_like(
        clean, generator=generator
    )
    if drop_prob > 0:
        mask: Tensor = torch.rand_like(
            noisy, generator=generator
        ) < drop_prob
        noisy[mask] = 0.0
    return noisy
