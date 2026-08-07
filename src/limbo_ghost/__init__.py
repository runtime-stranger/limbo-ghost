"""LIMBO-GHOST: Near-death neural decay and last-signal recovery analyzer.

Research-only toolkit for terminal-EEG analysis, real-time signal
reconstruction, and consciousness-complexity metrics.

Modules:
    processing: filtering, entropy, LZC, PLV, band-power metrics.
    models:     PyTorch denoising autoencoder + phase classifier + ONNX.
    data:       PhysioNet loaders and LSL stream generator.
    backend:    FastAPI WebSocket API with security middleware.
    utils:      logging, config, security helpers.
"""

__version__ = "0.1.0"
