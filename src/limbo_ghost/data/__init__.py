"""Data ingestion and streaming layer.

Submodules:
    physionet:     Offline loaders for PhysioNet clinical EEG datasets
                   (.edf/.mat) with automatic sampling scripts.
    lsl_stream:    Mock Lab Streaming Layer server that streams simulated
                   terminal EEG with realistic artifacts.
"""

from limbo_ghost.data.lsl_stream import (
    ArtifactConfig,
    PhaseScheduler,
    TerminalEegGenerator,
    TerminalLslStream,
)
from limbo_ghost.data.physionet import (
    PhysioNetDataset,
    download_physionet_dataset,
    load_edf_segment,
    load_mat_segment,
)

__all__ = [
    "ArtifactConfig",
    "PhaseScheduler",
    "PhysioNetDataset",
    "TerminalEegGenerator",
    "TerminalLslStream",
    "download_physionet_dataset",
    "load_edf_segment",
    "load_mat_segment",
]
