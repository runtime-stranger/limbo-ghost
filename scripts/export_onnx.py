"""Export a trained DAE checkpoint to a deployable ONNX artifact.

Usage:
    python scripts/export_onnx.py --checkpoint artifacts/dae.pt \
        --out artifacts/dae.onnx --window-len 512
"""

from __future__ import annotations

import argparse
from pathlib import Path

from limbo_ghost.models import DenoisingAutoencoder, export_model_to_onnx


def main() -> None:
    """Parse args and export the checkpoint to ONNX."""
    parser = argparse.ArgumentParser(description="Export DAE to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/dae.onnx"))
    parser.add_argument("--window-len", type=int, default=512)
    parser.add_argument("--latent", type=int, default=64)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model: DenoisingAutoencoder = DenoisingAutoencoder.from_checkpoint(
        str(args.checkpoint),
        window_len=args.window_len,
        latent_channels=args.latent,
    )
    dest: Path = export_model_to_onnx(
        model, args.out, window_len=args.window_len
    )
    print(f"exported -> {dest}")


if __name__ == "__main__":
    main()
