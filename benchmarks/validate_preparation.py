"""Validate staged forward preparation against the preparation-only baseline.

Each backend runs in a fresh process. Full complex spectra are written/read in
row blocks, avoiding an additional full-size host copy. Temporary arrays are
removed after comparison; reports retain only numerical metrics and provenance.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .benchmark_preparation import (
        ROOT,
        BenchmarkConfig,
        _backend,
        _config,
        _constructor_options,
        _crop_metadata,
        _git_metadata,
        _inputs,
        _metadata,
        _pad_fft,
        _write,
    )
    from .benchmark_python import _require_legacy_depth_sampling, _sampling_metadata
    from .validate_python import _metrics
else:
    from benchmark_preparation import (
        ROOT,
        BenchmarkConfig,
        _backend,
        _config,
        _constructor_options,
        _crop_metadata,
        _git_metadata,
        _inputs,
        _metadata,
        _pad_fft,
        _write,
    )
    from benchmark_python import _require_legacy_depth_sampling, _sampling_metadata
    from validate_python import _metrics


def _export_array(array, path=None):
    """Hash canonical row-major bytes, optionally storing the complete array."""
    dtype = np.dtype(
        "complex64"
        if array.dtype in (torch.complex64, np.dtype("complex64"))
        else "float32"
    )
    if array.dtype not in (
        torch.complex64,
        torch.float32,
        np.dtype("complex64"),
        np.dtype("float32"),
    ):
        raise AssertionError("Expected float32 or complex64 validation output")
    stored = (
        np.lib.format.open_memmap(
            path, mode="w+", dtype=dtype, shape=tuple(array.shape)
        )
        if path
        else None
    )
    digest = hashlib.sha256()
    for start in range(0, array.shape[0], 128):
        block = array[start : start + 128]
        if torch.is_tensor(block):
            block = block.detach().cpu().numpy()
        block = np.ascontiguousarray(block)
        if not np.isfinite(block).all():
            raise AssertionError("Validation output is not finite")
        digest.update(memoryview(block))
        if stored is not None:
            stored[start : start + 128] = block
    if stored is not None:
        stored.flush()
        del stored
    return {
        "sha256": digest.hexdigest(),
        "shape": list(array.shape),
        "dtype": str(dtype),
    }


def _export(payload):
    config = _config(payload["config"])
    backend = payload["backend"]
    directory = Path(payload["directory"])
    report = _metadata(backend, config)
    image, device, synchronize, metadata = _inputs(config)
    report.update(metadata)
    cls, preprocessing = _backend(backend)

    # Validate the stateless function used by the forward-stage benchmark too.
    windowed = preprocessing.apply_apodization(
        preprocessing.normalize_hologram(image.to(device)), config.apodization
    )
    spectrum, crop = _pad_fft(preprocessing, backend, windowed, config)
    synchronize()
    filename = f"{backend}_spectrum.npy"
    report["spectrum"] = {
        "filename": filename,
        **_export_array(spectrum, directory / filename),
    }
    report["padded_shape"] = list(spectrum.shape)
    report["crop_region"] = _crop_metadata(crop)
    report["actual_device"] = str(spectrum.device)
    del spectrum, windowed, crop

    engine = cls(image=image, **_constructor_options(config, device, backend))
    synchronize()
    prepared = engine.core if backend == "current" else engine
    report["original_shape"] = list(engine.original_shape)
    if (
        list(engine.padded_shape) != report["padded_shape"]
        or _crop_metadata(prepared.crop_region) != report["crop_region"]
    ):
        raise AssertionError(
            "Constructor and stateless preparation disagree on padding/crop"
        )
    constructor_spectrum = _export_array(prepared.spectrum)
    report["constructor_spectrum_sha256"] = constructor_spectrum["sha256"]
    report["constructor_matches_stateless_bitwise"] = (
        constructor_spectrum["sha256"] == report["spectrum"]["sha256"]
    )
    if not report["constructor_matches_stateless_bitwise"]:
        raise AssertionError(
            "Constructor and stateless preparation produced different spectra"
        )
    print(f"{backend}: exported full spectrum; constructor agrees bitwise", flush=True)

    report["outputs"] = []
    for index, depth in enumerate(payload["depths"]):
        output = engine.refocus(depth, output="numpy")
        synchronize()
        if output.shape != (config.height, config.width):
            raise AssertionError("Unexpected refocus shape")
        filename = f"{backend}_refocus_{index}.npy"
        report["outputs"].append(
            {
                "operation": "refocus",
                "depth_m": depth,
                "filename": filename,
                **_export_array(output, directory / filename),
            }
        )
        del output
    projection = engine.minimum_amplitude_projection(
        config.depth_min,
        config.depth_max,
        steps=payload["projection_steps"],
        batch_size=config.projection_batch_size,
        output="numpy",
    )
    synchronize()
    if projection.shape != (config.height, config.width, 2):
        raise AssertionError("Unexpected projection shape")
    filename = f"{backend}_projection.npy"
    report["outputs"].append(
        {
            "operation": "projection",
            "steps": payload["projection_steps"],
            "filename": filename,
            **_export_array(projection, directory / filename),
        }
    )
    report.update(
        _sampling_metadata(
            engine,
            config,
            payload["depths"],
            projection_steps=payload["projection_steps"],
        )
    )
    _write(directory / f"{backend}.json", report)
    print(f"{backend}: exported refocus and projection validation outputs", flush=True)


def _spectrum_metrics(actual_path, reference_path):
    actual = np.load(actual_path, mmap_mode="r", allow_pickle=False)
    reference = np.load(reference_path, mmap_mode="r", allow_pickle=False)
    if (
        actual.shape != reference.shape
        or actual.ndim != 2
        or actual.dtype != np.complex64
        or reference.dtype != np.complex64
    ):
        raise AssertionError("Spectra must have matching 2D complex64 shape")
    squared_error = squared_reference = maximum_error = maximum_reference = 0.0
    mismatch_count = 0
    exact_bits = True
    for start in range(0, actual.shape[0], 128):
        received = np.asarray(actual[start : start + 128])
        expected = np.asarray(reference[start : start + 128])
        if not np.isfinite(received).all() or not np.isfinite(expected).all():
            raise AssertionError("Spectrum is not finite")
        mismatch_count += int(np.count_nonzero(received != expected))
        exact_bits &= np.array_equal(received.view(np.uint32), expected.view(np.uint32))
        expected = expected.astype(np.complex128)
        difference = received.astype(np.complex128) - expected
        squared_error += float(
            np.sum(difference.real**2 + difference.imag**2, dtype=np.float64)
        )
        squared_reference += float(
            np.sum(expected.real**2 + expected.imag**2, dtype=np.float64)
        )
        maximum_error = max(maximum_error, float(np.max(np.abs(difference))))
        maximum_reference = max(maximum_reference, float(np.max(np.abs(expected))))
    return {
        "finite": True,
        "bitwise_equal": bool(exact_bits),
        "complex_value_mismatches": mismatch_count,
        "normalized_rmse": float(
            np.sqrt(squared_error / max(squared_reference, np.finfo(float).tiny))
        ),
        "max_absolute_error": maximum_error,
        "reference_peak_magnitude": maximum_reference,
        "max_error_over_reference_peak": maximum_error
        / max(maximum_reference, np.finfo(float).tiny),
    }


def validate(
    config=None,
    output_path=None,
    *,
    depths=(0.005, 0.010, 0.015),
    projection_steps=10,
    spectrum_normalized_rmse_limit=1e-5,
    spectrum_relative_peak_error_limit=1e-5,
    amplitude_normalized_rmse_limit=1e-5,
    amplitude_absolute_error_limit=2e-5,
    require_exact_projection_depths=True,
):
    """Historical spectrum/output check for a dimensional-depth current backend.

    Current carrier-removed propagation uses validate_dimensionless instead.
    """
    config = _config(config)
    depths = tuple(float(depth) for depth in depths)
    if not depths or not np.isfinite(depths).all():
        raise ValueError("Provide finite validation depths")
    if not isinstance(projection_steps, int) or projection_steps < 1:
        raise ValueError("projection_steps must be positive")
    limits = dict(
        spectrum_normalized_rmse=spectrum_normalized_rmse_limit,
        spectrum_relative_peak_error=spectrum_relative_peak_error_limit,
        amplitude_normalized_rmse=amplitude_normalized_rmse_limit,
        amplitude_absolute_error=amplitude_absolute_error_limit,
    )
    if any(not np.isfinite(value) or value < 0 for value in limits.values()):
        raise ValueError("Validation limits must be finite and nonnegative")
    _require_legacy_depth_sampling()
    output_path = Path(
        output_path or ROOT / "benchmarks/results/separable_padding/validation.json"
    ).resolve()
    report = {
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "depths_m": list(depths),
        "projection_steps": projection_steps,
        "git": _git_metadata(),
        "backend_process_isolation": True,
        "limits": limits,
        "require_exact_projection_depths": require_exact_projection_depths,
        "backends": {},
        "comparisons": [],
    }
    _write(output_path, report)
    try:
        with tempfile.TemporaryDirectory(
            prefix="holorefocus-preparation-validation-"
        ) as temporary:
            directory = Path(temporary)
            code = "import json,sys; from benchmarks.validate_preparation import _export; _export(json.load(sys.stdin))"
            for backend in ("reference_bdf2", "current"):
                payload = dict(
                    backend=backend,
                    config=asdict(config),
                    directory=str(directory),
                    depths=list(depths),
                    projection_steps=projection_steps,
                )
                subprocess.run(
                    [sys.executable, "-c", code],
                    input=json.dumps(payload),
                    text=True,
                    cwd=ROOT,
                    check=True,
                )
                report["backends"][backend] = json.loads(
                    (directory / f"{backend}.json").read_text()
                )
                _write(output_path, report)
            reference, current = (
                report["backends"]["reference_bdf2"],
                report["backends"]["current"],
            )
            for key in (
                "input_sha256",
                "original_shape",
                "padded_shape",
                "crop_region",
                "actual_device",
                "depth_sampling_model",
                "projection_result_depths_m",
            ):
                if reference[key] != current[key]:
                    raise AssertionError(f"Validation backends differ in {key}")
            report["input_sha256"] = reference["input_sha256"]
            report["padded_shape"] = reference["padded_shape"]
            metrics = _spectrum_metrics(
                directory / current["spectrum"]["filename"],
                directory / reference["spectrum"]["filename"],
            )
            report["spectrum_comparison"] = {
                **metrics,
                "passed": metrics["normalized_rmse"] <= spectrum_normalized_rmse_limit
                and metrics["max_error_over_reference_peak"]
                <= spectrum_relative_peak_error_limit,
            }
            if (
                len(reference["outputs"]) != len(depths) + 1
                or len(current["outputs"]) != len(depths) + 1
            ):
                raise AssertionError("Missing validation output")
            for expected, received in zip(reference["outputs"], current["outputs"]):
                projection = expected["operation"] == "projection"
                if expected["operation"] != received["operation"] or expected.get(
                    "depth_m"
                ) != received.get("depth_m"):
                    raise AssertionError("Validation output order differs")
                metrics = _metrics(
                    directory / received["filename"],
                    directory / expected["filename"],
                    projection=projection,
                )
                row = {"operation": expected["operation"], **metrics}
                row.update(
                    {"steps": projection_steps}
                    if projection
                    else {"depth_m": expected["depth_m"]}
                )
                row["amplitude_passed"] = (
                    metrics["amplitude_normalized_rmse"]
                    <= amplitude_normalized_rmse_limit
                    and metrics["amplitude_max_absolute_error"]
                    <= amplitude_absolute_error_limit
                )
                row["passed"] = row["amplitude_passed"] and (
                    not projection
                    or not require_exact_projection_depths
                    or metrics["depths_exact"]
                )
                report["comparisons"].append(row)
                _write(output_path, report)
            report["passed"] = report["spectrum_comparison"]["passed"] and all(
                row["passed"] for row in report["comparisons"]
            )
            if not report["passed"]:
                raise AssertionError(
                    "Preparation validation failed; see spectrum and output metrics"
                )
        report.update(
            status="complete", completed_utc=datetime.now(timezone.utc).isoformat()
        )
        _write(output_path, report)
        return report
    except BaseException as error:
        report.update(
            status="failed",
            passed=False,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        _write(output_path, report)
        raise


if __name__ == "__main__":
    config = BenchmarkConfig()
    output_path = ROOT / "benchmarks/results/separable_padding/validation.json"
    validate(config, output_path)
