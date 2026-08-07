"""Train the DenoisingAutoencoder on synthetic terminal-EEG windows.

Usage:
    python scripts/train_dae.py --epochs 200 --window-len 512 \
        --out artifacts/dae.pt --seed 42

The script is fully deterministic: fixed seed, fixed data synthesis, and
CPU execution by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from limbo_ghost.models import DenoisingAutoencoder, corrupt_signal


def make_dataset(
    n: int,
    window_len: int,
    fs: float,
    seed: int,
) -> TensorDataset:
    """Synthesize structured oscillatory EEG-like windows.

    Args:
        n: Number of windows.
        window_len: Samples per window.
        fs: Sampling rate (Hz), used to build the time axis.
        seed: RNG seed.

    Returns:
        A ``TensorDataset`` of ``(corrupted, clean)`` pairs.
    """
    torch.manual_seed(seed)
    t: Tensor = torch.arange(window_len) / fs
    freqs: Tensor = torch.rand(n, 1) * 25.0 + 5.0
    phases: Tensor = torch.rand(n, 1) * 2 * torch.pi
    clean: Tensor = (
        torch.sin(2 * torch.pi * freqs * t + phases)
        + 0.35 * torch.sin(3 * torch.pi * freqs * t + phases)
    ).unsqueeze(1)
    noisy: Tensor = corrupt_signal(clean, noise_std=0.5, drop_prob=0.05)
    return TensorDataset(noisy, clean)


def main() -> None:
    """Parse args, train, and save the checkpoint."""
    parser = argparse.ArgumentParser(description="Train the LIMBO-GHOST DAE.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window-len", type=int, default=512)
    parser.add_argument("--latent", type=int, default=64)
    parser.add_argument("--n-samples", type=int, default=8192)
    parser.add_argument("--fs", type=float, default=250.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("artifacts/dae.pt"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    dataset = make_dataset(args.n_samples, args.window_len, args.fs, args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    model: DenoisingAutoencoder = DenoisingAutoencoder(
        window_len=args.window_len, latent_channels=args.latent, seed=args.seed
    )
    optimizer: torch.optim.Adam = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion: nn.MSELoss = nn.MSELoss()

    model.train()
    for epoch in range(args.epochs):
        total: float = 0.0
        for noisy, clean in loader:
            optimizer.zero_grad()
            loss: Tensor = criterion(model(noisy), clean)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(noisy)
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:>3}  loss={total / len(dataset):.5f}")

    torch.save({"model_state": model.state_dict()}, args.out)
    print(f"saved checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
