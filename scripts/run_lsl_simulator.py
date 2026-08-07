"""Run the terminal-EEG simulator as a standalone LSL stream.

Usage:
    python scripts/run_lsl_simulator.py --seconds 60 --channels 8 --seed 42
"""

from __future__ import annotations

import argparse
import time

from limbo_ghost.data import TerminalLslStream


def main() -> None:
    """Parse args and stream simulated EEG over LSL."""
    parser = argparse.ArgumentParser(description="Stream simulated terminal EEG.")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--fs", type=float, default=250.0)
    parser.add_argument("--channels", type=int, default=8)
    parser.add_argument("--chunk-s", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", type=str, default="LIMBO-GHOST-EEG")
    args = parser.parse_args()

    print(
        f"Streaming '{args.name}' | fs={args.fs} Hz | "
        f"{args.channels} channels | {args.seconds}s simulated time"
    )
    start: float = time.monotonic()
    with TerminalLslStream(
        fs=args.fs,
        n_channels=args.channels,
        chunk_s=args.chunk_s,
        stream_name=args.name,
        seed=args.seed,
    ) as stream:
        for _ in stream.run_for(args.seconds):
            pass
    elapsed: float = time.monotonic() - start
    print(f"streamed {args.seconds}s simulated in {elapsed:.1f}s real time")


if __name__ == "__main__":
    main()
