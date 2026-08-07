"""PyTorch -> ONNX export and zero-dependency edge inference.

The ONNX path decouples the research model from the runtime: the deployed
``.onnx`` artifact runs on the CPU with ``onnxruntime`` at near-native
speed, with no PyTorch dependency. This is the "edge PC" execution layer
described in the architecture.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from limbo_ghost.models.autoencoder import DenoisingAutoencoder
from limbo_ghost.utils.logger import log_event

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExportConfig:
    """Configuration controlling ONNX graph export."""

    opset_version: int = 13
    dynamic_batch: bool = True
    dynamic_window: bool = False
    optimize: bool = True


def export_model_to_onnx(
    model: DenoisingAutoencoder,
    output_path: str | Path,
    window_len: int = 512,
    config: ExportConfig | None = None,
) -> Path:
    """Export a trained autoencoder to an ONNX graph.

    Args:
        model: Trained :class:`DenoisingAutoencoder` in eval mode.
        output_path: Destination for the ``.onnx`` file.
        window_len: Input window length used for the graph signature.
        config: Export configuration.

    Returns:
        Resolved path of the written ONNX artifact.

    Raises:
        RuntimeError: If ``onnx`` or ``torch.onnx`` cannot produce a graph.
    """
    import torch

    cfg: ExportConfig = config or ExportConfig()
    dest: Path = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    sample: torch.Tensor = torch.randn(1, 1, window_len)
    dynamic_axes: dict[str, dict[int, str]] | None = None
    if cfg.dynamic_batch:
        dynamic_axes = {"input": {0: "batch"}, "output": {0: "batch"}}

    try:
        torch.onnx.export(
            model,
            (sample,),
            str(dest),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes=dynamic_axes,
            opset_version=cfg.opset_version,
            do_constant_folding=cfg.optimize,
            dynamo=False,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(f"ONNX export failed: {exc}") from exc

    log_event("onnx.exported", model=str(dest), onnx_ok=True)
    return dest


class OnnxInferenceEngine:
    """Minimal onnxruntime wrapper for zero-dependency edge execution."""

    def __init__(self, model_path: str | Path, device: str = "cpu") -> None:
        """Load an ONNX model into an inference session.

        Args:
            model_path: Path to the ``.onnx`` artifact.
            device: Execution device (``"cpu"`` or ``"gpu"``).

        Raises:
            RuntimeError: If ``onnxruntime`` is unavailable or the file
                cannot be loaded.
        """
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required for ONNX inference. "
                "Install with: pip install onnxruntime"
            ) from exc

        path_str: str = str(model_path)
        providers: list[str] = []
        if device == "gpu":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        try:
            self.session = ort.InferenceSession(path_str, providers=providers)
        except Exception as exc:
            raise RuntimeError(f"Failed to load ONNX session from {path_str}: {exc}") from exc
        self.input_name: str = self.session.get_inputs()[0].name
        self.output_name: str = self.session.get_outputs()[0].name
        self.window_len: int = self._infer_window_len()

    def _infer_window_len(self) -> int:
        """Derive the fixed input window length from the ONNX graph.

        Returns:
            The expected trailing dimension of the input tensor.

        Raises:
            RuntimeError: If the graph exposes dynamic trailing dimensions.
        """
        shape = self.session.get_inputs()[0].shape
        if shape is None or len(shape) != 3 or shape[-1] is None:
            raise RuntimeError(
                "ONNX graph has non-3D or dynamic input shape; window padding "
                "is unavailable."
            )
        return int(shape[-1])

    def reconstruct(self, waveform: np.ndarray) -> np.ndarray:
        """Reconstruct a denoised waveform from corrupted input.

        Args:
            waveform: Corrupted waveform, shape ``(n_chunks, 1, window_len)``
                or ``(1, window_len)``. Windows shorter than the model's
                expected length are zero-padded on the trailing edge and
                the padding is stripped from the output.

        Returns:
            Denoised waveform with the same leading shape.

        Raises:
            ValueError: If the waveform has an incompatible leading shape.
        """
        x: np.ndarray = np.asarray(waveform, dtype=np.float32)
        if x.ndim == 2:
            x = x[np.newaxis, ...]
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError(
                "Expected input shape (batch, 1, window_len) or (1, window_len)."
            )
        original_len: int = x.shape[-1]
        if original_len > self.window_len:
            raise ValueError(
                f"Window length {original_len} exceeds model window {self.window_len}."
            )
        if original_len < self.window_len:
            pad_width = self.window_len - original_len
            x = np.pad(
                x,
                ((0, 0), (0, 0), (0, pad_width)),
                mode="constant",
                constant_values=0.0,
            )
        out: np.ndarray = self.session.run(
            [self.output_name], {self.input_name: x}
        )[0]
        return out[..., :original_len]

    def reconstruct_with_latency(self, waveform: np.ndarray) -> tuple[np.ndarray, float]:
        """Reconstruct and measure inference latency in milliseconds.

        Args:
            waveform: Corrupted waveform, shape ``(1, window_len)``.

        Returns:
            ``(denoised, latency_ms)``.
        """
        start: float = time.perf_counter()
        out: np.ndarray = self.reconstruct(waveform)
        latency_ms: float = (time.perf_counter() - start) * 1000.0
        return out, latency_ms
