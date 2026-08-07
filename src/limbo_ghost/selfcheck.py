"""LIMBO-GHOST demo/self-test entry point.

Runs the full stack offline (no network, no model) to verify the install:

    python -m limbo_ghost.selfcheck
"""

from __future__ import annotations

from limbo_ghost.data import TerminalEegGenerator
from limbo_ghost.processing import ProcessingConfig, ProcessingPipeline
from limbo_ghost.utils.logger import configure_logging, log_event


def main() -> None:
    """Run an offline smoke test of the analysis pipeline."""
    configure_logging("INFO")
    gen = TerminalEegGenerator(fs=250, n_channels=8, seed=7)
    pipeline = ProcessingPipeline(ProcessingConfig(fs=250.0))
    for t_start in (0.0, 13.0, 24.0, 31.0):
        waveform, phase = gen.generate_window(t_start=t_start, window_s=2.0)
        frame = pipeline.run(waveform)
        print(
            f"t={t_start:>4.1f}s phase={phase:<20} "
            f"entropy={frame.spectral_entropy:.3f} "
            f"lzc={frame.lempel_ziv_complexity:.3f} "
            f"plv={frame.phase_locking_value:.3f} "
            f"collapse={frame.collapse_index:.3f}"
        )
    log_event("selfcheck.ok")


if __name__ == "__main__":
    main()
