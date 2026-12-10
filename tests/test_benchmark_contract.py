"""Small CPU-only checks of benchmark provenance and validation decisions."""

import hashlib
import json

import numpy as np
import pytest

from benchmarks.benchmark_python import (
    ROOT,
    BenchmarkConfig,
    _config,
    _reference_class,
    _select_device,
    _summarize,
)
from benchmarks.validate_python import _metrics


def test_reference_snapshot_matches_original_manifest():
    manifest = json.loads((ROOT / "benchmarks/reference_manifest.json").read_text())
    assert manifest["commit"] == "acc0272252b207e1ed1d93f392e9afe05da6446c"
    assert set(manifest["sha256"]) == {
        "__init__.py",
        "analysis.py",
        "hologram.py",
        "preprocessing.py",
        "propagation.py",
    }
    for name, expected in manifest["sha256"].items():
        assert (
            hashlib.sha256(
                (ROOT / "benchmarks/python_reference" / name).read_bytes()
            ).hexdigest()
            == expected
        )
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
    metrics = _metrics(
        tmp_path / "actual.npy", tmp_path / "expected.npy", projection=True
    )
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


@pytest.mark.parametrize("current", [False, True])
def test_sampling_metadata_tracks_actual_units_and_device_rounding(current):
    import math
    from types import SimpleNamespace

    import torch

    from benchmarks.benchmark_python import _sampling_metadata

    config = BenchmarkConfig(device="cpu", depth_count=7)
    engine = SimpleNamespace(
        device=torch.device("cpu"), **({"core": object()} if current else {})
    )
    depths = [0.015, 0.005, 0.010]
    report = _sampling_metadata(engine, config, depths)
    assert report["refocus_requested_depths_m"] == depths
    if current:
        phases = torch.tensor(
            [(depth / config.wavelength) * math.tau for depth in depths],
            dtype=torch.float32,
        )
        projection = torch.linspace(
            (config.depth_min / config.wavelength) * math.tau,
            (config.depth_max / config.wavelength) * math.tau,
            7,
        )
        assert report["refocus_phase_float32_rad"] == phases.tolist()
        assert report["projection_phase_float32_rad"] == projection.tolist()
        assert (
            report["projection_result_depths_m"]
            == ((projection / math.tau) * config.wavelength).tolist()
        )
        assert "refocus_float32_depths_m" not in report
    else:
        projection = torch.linspace(config.depth_min, config.depth_max, 7)
        assert report["refocus_float32_depths_m"] == [
            float(np.float32(value)) for value in depths
        ]
        assert report["projection_result_depths_m"] == projection.tolist()
        assert "refocus_phase_float32_rad" not in report


@pytest.mark.parametrize("module", ["validate_python", "validate_preparation"])
def test_historical_validation_rejects_phase_backend_before_workers(
    module, monkeypatch, tmp_path
):
    import importlib

    validator = importlib.import_module(f"benchmarks.{module}")
    monkeypatch.setattr(
        validator.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("started a worker"),
    )
    output = tmp_path / "validation.json"
    with pytest.raises(ValueError, match="validate_dimensionless"):
        validator.validate(BenchmarkConfig(device="cpu", height=2, width=3), output)
    assert not output.exists()
