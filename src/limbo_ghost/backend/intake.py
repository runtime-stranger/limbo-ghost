"""From uploaded files to a report. Runs on the server and inside the browser."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from limbo_ghost.backend.report import analyse_recording
from limbo_ghost.data.formats import open_upload


def analyse_files(
    root: Path | str, names: list[str], fs_hint: float = 250.0, title: str = "",
    category: str = "auto",
    reconstruct: Callable[[np.ndarray], list[float] | None] | None = None,
) -> dict[str, Any]:
    """Analyse files that belong together.

    Returns:
        The report. A document adds ``document``; one without EEG traces returns
        only that summary, marked ``no_signal``, because nothing was measured.

    Raises:
        RecordingError: When the upload cannot be used.
    """
    with open_upload(Path(root), names, fs_hint) as opened:
        if opened.recording is None:
            return {"ok": True, "no_signal": True, "filename": opened.name,
                    "document": opened.document}
        report = analyse_recording(opened.recording, opened.name, title, category, reconstruct)
    report["document"] = opened.document
    return report
