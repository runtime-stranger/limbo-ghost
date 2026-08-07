"""LIMBO-GHOST machine-learning models.

The reconstruction + inference engine draws a direct mathematical parallel
to black-box last-signal recovery: given a heavily corrupted waveform, the
denoising autoencoder rebuilds the underlying neural structure, and the
phase classifier labels the current stage of neural decay.

Submodules:
    autoencoder:    1D-CNN denoising autoencoder (PyTorch).
    classifier:     Phase classifier head (PyTorch).
    onnx_export:    PyTorch -> ONNX conversion and edge inference wrapper.
"""

from limbo_ghost.models.autoencoder import (
    DenoisingAutoencoder,
    corrupt_signal,
)
from limbo_ghost.models.classifier import PHASE_LABELS, PhaseClassifier
from limbo_ghost.models.onnx_export import (
    ExportConfig,
    OnnxInferenceEngine,
    export_model_to_onnx,
)

__all__ = [
    "PHASE_LABELS",
    "DenoisingAutoencoder",
    "ExportConfig",
    "OnnxInferenceEngine",
    "PhaseClassifier",
    "corrupt_signal",
    "export_model_to_onnx",
]
