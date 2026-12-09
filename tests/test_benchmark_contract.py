"""Small CPU-only checks of benchmark provenance and validation decisions."""

import hashlib
import json

import numpy as np
import pytest

from benchmarks.benchmark_python import ROOT, BenchmarkConfig, _config, _reference_class, _select_device, _summarize
from benchmarks.validate_python import _metrics


def test_reference_snapshot_matches_original_manifest():
    manifest = json.loads((ROOT / "benchmarks/reference_manifest.json").read_text())
    assert manifest["commit"] == "acc0272252b207e1ed1d93f392e9afe05da6446c"
    assert set(manifest["sha256"]) == {"__init__.py", "analysis.py", "hologram.py", "preprocessing.py", "propagation.py"}
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((ROOT / "benchmarks/python_reference" / name).read_bytes()).hexdigest() == expected
    assert _reference_class().__module__.startswith("_holorefocus_original_benchmark.")


def test_gpu_request_never_silently_falls_back_to_cpu(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="no CPU fallback"):
        _select_device("gpu")
    assert _select_device("cpu").type == "cpu"


def test_projection_depth_mismatch_is_separate_from_amplitude_error(tmp_path):
    expected = np.zeros((3, 4, 2), dtype=np.float32)
    expected[..., 0] = 0.5
    expected[..., 1] = 0.005
    actual = expected.copy()
    actual[1, 2, 1] = 0.015
    np.save(tmp_path / "expected.npy", expected)
    np.save(tmp_path / "actual.npy", actual)
    metrics = _metrics(tmp_path / "actual.npy", tmp_path / "expected.npy", projection=True)
    assert metrics["amplitude_normalized_rmse"] == 0
    assert metrics["amplitude_mismatch_pixels"] == 0
    assert metrics["depth_mismatch_pixels"] == 1
    assert metrics["depth_mismatch_fraction"] == 1 / 12
    assert metrics["depths_exact"] is False
    assert metrics["bitwise_equal"] is False


def test_scalar_metrics_cover_all_rows_and_reject_nonfinite_output(tmp_path):
    expected = np.ones((131, 3), dtype=np.float32)
    actual = expected.copy()
    actual[-1, -1] = 1.5
    np.save(tmp_path / "expected.npy", expected)
    np.save(tmp_path / "actual.npy", actual)
    metrics = _metrics(tmp_path / "actual.npy", tmp_path / "expected.npy")
    assert metrics["amplitude_max_absolute_error"] == 0.5
    assert metrics["amplitude_mismatch_pixels"] == 1
    assert metrics["amplitude_rmse"] == pytest.approx(0.5 / np.sqrt(expected.size))
    actual[-1, -1] = np.nan
    np.save(tmp_path / "actual.npy", actual)
    with pytest.raises(AssertionError, match="nonfinite"):
        _metrics(tmp_path / "actual.npy", tmp_path / "expected.npy")


def test_bitwise_equality_is_not_confused_with_numeric_equality(tmp_path):
    expected = np.zeros((2, 3), dtype=np.float32)
    actual = expected.copy()
    actual[0, 0] = -0.0
    np.save(tmp_path / "expected.npy", expected)
    np.save(tmp_path / "actual.npy", actual)
    metrics = _metrics(tmp_path / "actual.npy", tmp_path / "expected.npy")
    assert metrics["amplitude_mismatch_pixels"] == 0
    assert metrics["bitwise_equal"] is False


def test_summary_preserves_samples_and_is_reproducible():
    config = BenchmarkConfig(trials=3, bootstrap_samples=100)
    actual = _summarize([1.0, 2.0, 6.0], config)
    assert actual == _summarize([1.0, 2.0, 6.0], config)
    assert actual["mean_seconds"] == 3.0
    assert actual["median_seconds"] == 2.0
    assert actual["trials"] == 3
    assert actual["max_seconds"] == 6.0
    with pytest.raises(ValueError):
        _config(BenchmarkConfig(trials=0))
