"""LIMBO-GHOST signal processing package.

This package implements the full mathematical pipeline for terminal-EEG
analysis: frequency-domain filtering, artifact removal, and the core
consciousness/complexity metrics (spectral entropy, Lempel-Ziv complexity,
phase-locking value, band-power ratios).

Submodules:
    filters:    Bandpass/notch filtering and wavelet denoising.
    entropy:    Spectral entropy and related disorder metrics.
    complexity: Lempel-Ziv complexity (information density).
    coherence:  Phase-locking value / phase coherence across channels.
    bandpower:  Canonical EEG band power ratios.
    pipeline:   End-to-end orchestration of the above.
"""

from limbo_ghost.processing.bandpower import band_power, band_power_ratio
from limbo_ghost.processing.coherence import (
    phase_locking_value,
    phase_locking_value_matrix,
)
from limbo_ghost.processing.complexity import lempel_ziv_complexity
from limbo_ghost.processing.entropy import (
    spectral_entropy,
    spectral_entropy_band,
)
from limbo_ghost.processing.filters import (
    bandpass_filter,
    notch_filter,
    wavelet_denoise,
)
from limbo_ghost.processing.pipeline import (
    FeatureFrame,
    ProcessingConfig,
    ProcessingPipeline,
)

__all__ = [
    "FeatureFrame",
    "ProcessingConfig",
    "ProcessingPipeline",
    "band_power",
    "band_power_ratio",
    "bandpass_filter",
    "lempel_ziv_complexity",
    "notch_filter",
    "phase_locking_value",
    "phase_locking_value_matrix",
    "spectral_entropy",
    "spectral_entropy_band",
    "wavelet_denoise",
]
