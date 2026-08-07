"""Tests for the data layer (PhysioNet loaders + LSL simulator)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.io import savemat

from limbo_ghost.data import (
    PhaseScheduler,
    PhysioNetDataset,
    TerminalEegGenerator,
    load_mat_segment,
)
from limbo_ghost.models import PHASE_LABELS


class TestGenerator:
    """Terminal EEG simulator correctness."""

    def test_phase_schedule(self) -> None:
        sched: PhaseScheduler = PhaseScheduler(
            phase_durations_s=(10.0, 10.0, 6.0, 8.0)
        )
        assert sched.phase_for(0.0) == "NORMAL"
        assert sched.phase_for(12.0) == "HYPOXIA"
        assert sched.phase_for(25.0) == "TERMINAL_DISCHARGE"
        assert sched.phase_for(30.0) == "ISOELECTRIC_FLATLINE"
        assert sched.phase_for(1e9) == "ISOELECTRIC_FLATLINE"

    def test_window_shape(self) -> None:
        gen: TerminalEegGenerator = TerminalEegGenerator(fs=250, n_channels=8, seed=42)
        w, phase = gen.generate_window(t_start=0.0, window_s=2.0)
        assert w.shape == (8, 500)
        assert phase in PHASE_LABELS

    def test_deterministic_seed(self) -> None:
        a: TerminalEegGenerator = TerminalEegGenerator(fs=250, n_channels=8, seed=1)
        b: TerminalEegGenerator = TerminalEegGenerator(fs=250, n_channels=8, seed=1)
        wa, _ = a.generate_window(0.0, 1.0)
        wb, _ = b.generate_window(0.0, 1.0)
        assert np.allclose(wa, wb)

    def test_requires_two_channels(self) -> None:
        with pytest.raises(ValueError):
            TerminalEegGenerator(fs=250, n_channels=1)


class TestPhysioNet:
    """Offline dataset handling."""

    def test_dataset_dir_creation(self, tmp_path) -> None:
        ds: PhysioNetDataset = PhysioNetDataset(local_dir=tmp_path / "data")
        assert ds.local_dir.exists()

    def test_list_files(self, tmp_path) -> None:
        ds_dir = tmp_path / "data"
        ds_dir.mkdir(exist_ok=True)
        (ds_dir / "a.edf").write_bytes(b"")
        (ds_dir / "b.txt").write_bytes(b"")
        ds: PhysioNetDataset = PhysioNetDataset(local_dir=ds_dir)
        files = ds.list_files("*.edf")
        assert len(files) == 1
        assert files[0].name == "a.edf"


class TestMatLoader:
    """MATLAB .mat segment loader."""

    def test_load_mat(self, tmp_path) -> None:
        path = tmp_path / "eeg.mat"
        rng = np.random.default_rng(0)
        data = rng.standard_normal((8, 500))
        savemat(str(path), {"data": data, "fs": np.array([250.0])})
        out, fs, channels = load_mat_segment(str(path))
        assert out.shape == (8, 500)
        assert fs == 250.0
        assert len(channels) == 8

    def test_missing_field(self, tmp_path) -> None:
        path = tmp_path / "bad.mat"
        savemat(str(path), {"other": np.zeros(5)})
        with pytest.raises(ValueError):
            load_mat_segment(str(path), field="data")
