"""Historical strict dimensional-depth comparison; current accuracy uses validate_dimensionless."""

import hashlib
import json
import subprocess
import sys
import tempfile
import traceback
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

if __package__:
    from .benchmark_python import (
        ROOT,
        BenchmarkConfig,
        _config,
        _git_metadata,
        _host_refocus,
        _metadata,
        _prepare,
        _projection,
        _require_legacy_depth_sampling,
        _sampling_metadata,
        _write,
    )
else:
    from benchmark_python import (
        ROOT,
        BenchmarkConfig,
        _config,
        _git_metadata,
        _host_refocus,
        _metadata,
        _prepare,
        _projection,
        _require_legacy_depth_sampling,
        _sampling_metadata,
        _write,
    )


def _export(payload):
    """Child entry point; only this worker owns a prepared GPU engine."""
    config = _config(payload["config"])
    backend = payload["backend"]
    directory = Path(payload["directory"])
    metadata = _metadata(backend, config)
    engine, synchronize, prepared = _prepare(backend, config)
    metadata.update(prepared)
    metadata["outputs"] = []

    def save(array, name, **description):
        shape = (
            (config.height, config.width, 2)
            if description["operation"] == "projection"
            else (config.height, config.width)
        )
        if (
            not isinstance(array, np.ndarray)
            or array.dtype != np.float32
            or array.shape != shape
        ):
            raise AssertionError("Validation output has an unexpected dtype or shape")
        if not np.isfinite(array).all():
            raise AssertionError("Validation output is not finite")
        np.save(directory / name, array, allow_pickle=False)
        metadata["outputs"].append(
            {
                **description,
                "filename": name,
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256": hashlib.sha256(
                    memoryview(np.ascontiguousarray(array))
                ).hexdigest(),
            }
        )

    for index, depth in enumerate(payload["depths"]):
        array = _host_refocus(engine, backend, depth)
        synchronize()
        save(array, f"{backend}_{index}.npy", operation="refocus", depth_m=depth)
        del array
        print(f"{backend}: validated/exported refocus at {depth:g} m", flush=True)
    projection_config = replace(config, depth_count=payload["projection_steps"])
    projection = _projection(engine, backend, projection_config)
    synchronize()
    save(
        projection,
        f"{backend}_projection.npy",
        operation="projection",
        steps=projection_config.depth_count,
    )
    metadata.update(
        _sampling_metadata(
            engine,
            config,
            payload["depths"],
            projection_steps=projection_config.depth_count,
        )
    )
    _write(directory / f"{backend}.json", metadata)
    print(
        f"{backend}: validated/exported {projection_config.depth_count}-depth projection",
        flush=True,
    )


def _metrics(actual_path, reference_path, *, projection=False):
    actual = np.load(actual_path, mmap_mode="r", allow_pickle=False)
    reference = np.load(reference_path, mmap_mode="r", allow_pickle=False)
    if (
        actual.shape != reference.shape
        or actual.dtype != np.float32
        or reference.dtype != np.float32
    ):
        raise AssertionError("Validation arrays must have matching float32 shape")
    if actual.ndim != (3 if projection else 2) or (
        projection and actual.shape[-1] != 2
    ):
        raise AssertionError("Unexpected validation array rank/channels")
    squared_error = squared_reference = max_error = 0.0
    amplitude_mismatches = depth_mismatches = 0
    exact_bits = True
    pixels = actual.shape[0] * actual.shape[1]
    for start in range(0, actual.shape[0], 128):
        actual_block = np.asarray(actual[start : start + 128])
        reference_block = np.asarray(reference[start : start + 128])
        if (
            not np.isfinite(actual_block).all()
            or not np.isfinite(reference_block).all()
        ):
            raise AssertionError("Validation contains nonfinite output")
        exact_bits &= np.array_equal(
            actual_block.view(np.uint32), reference_block.view(np.uint32)
        )
        amplitude_actual = actual_block[..., 0] if projection else actual_block
        amplitude_reference = reference_block[..., 0] if projection else reference_block
        amplitude_mismatches += int(
            np.count_nonzero(amplitude_actual != amplitude_reference)
        )
        difference = amplitude_actual.astype(np.float64) - amplitude_reference
        squared_error += float(np.sum(difference * difference, dtype=np.float64))
        squared_reference += float(
            np.sum(amplitude_reference.astype(np.float64) ** 2, dtype=np.float64)
        )
        max_error = max(max_error, float(np.max(np.abs(difference))))
        if projection:
            depth_mismatches += int(
                np.count_nonzero(actual_block[..., 1] != reference_block[..., 1])
            )
    result = {
        "finite": True,
        "bitwise_equal": bool(exact_bits),
        "amplitude_rmse": float(np.sqrt(squared_error / pixels)),
        "amplitude_normalized_rmse": float(
            np.sqrt(squared_error / max(squared_reference, np.finfo(float).tiny))
        ),
        "amplitude_max_absolute_error": max_error,
        "amplitude_mismatch_pixels": amplitude_mismatches,
    }
    if projection:
        result.update(
            depth_mismatch_pixels=depth_mismatches,
            depth_mismatch_fraction=depth_mismatches / pixels,
            depths_exact=depth_mismatches == 0,
        )
    return result


def validate(
    config=None,
    output_path=None,
    *,
    depths=(0.005, 0.010, 0.015),
    projection_steps=10,
    normalized_rmse_limit=1e-5,
    max_absolute_error_limit=2e-5,
    require_exact_projection_depths=True,
):
    """Compare all pixels; keep only metrics/provenance after workers exit.

    Amplitude tolerances permit FFT floating-point differences across devices.
    Projection depth mismatches are counted separately and fail by default.
    """
    config = _config(config)
    depths = tuple(float(depth) for depth in depths)
    if not depths or not np.isfinite(depths).all():
        raise ValueError("Provide at least one finite validation depth")
    if not isinstance(projection_steps, int) or projection_steps < 1:
        raise ValueError("projection_steps must be positive")
    if (
        not np.isfinite([normalized_rmse_limit, max_absolute_error_limit]).all()
        or min(normalized_rmse_limit, max_absolute_error_limit) < 0
    ):
        raise ValueError("Validation limits must be finite and nonnegative")
    _require_legacy_depth_sampling()
    output_path = Path(
        output_path or ROOT / "benchmarks/results/api_cleanup/validation.json"
    ).resolve()
    report = {
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "depths_m": list(depths),
        "projection_steps": projection_steps,
        "git": _git_metadata(),
        "backend_process_isolation": True,
        "normalized_rmse_limit": normalized_rmse_limit,
        "max_absolute_error_limit": max_absolute_error_limit,
        "require_exact_projection_depths": require_exact_projection_depths,
        "backends": {},
        "comparisons": [],
    }
    _write(output_path, report)
    try:
        with tempfile.TemporaryDirectory(prefix="holorefocus-validation-") as temporary:
            directory = Path(temporary)
            code = "import json,sys; from benchmarks.validate_python import _export; _export(json.load(sys.stdin))"
            for backend in ("reference", "current"):
                payload = dict(
                    config=asdict(config),
                    backend=backend,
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
                report["backends"]["reference"],
                report["backends"]["current"],
            )
            for key in (
                "input_sha256",
                "original_shape",
                "padded_shape",
                "actual_device",
                "depth_sampling_model",
                "projection_result_depths_m",
            ):
                if reference[key] != current[key]:
                    raise AssertionError(f"Backends differ in {key}")
            if reference["original_shape"] != [config.height, config.width]:
                raise AssertionError(
                    "Engine original shape differs from requested image"
                )
            report["input_sha256"] = reference["input_sha256"]
            report["padded_shape"] = reference["padded_shape"]
            if (
                len(reference["outputs"]) != len(depths) + 1
                or len(current["outputs"]) != len(depths) + 1
            ):
                raise AssertionError("Missing validation outputs")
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
                if projection:
                    row["steps"] = projection_steps
                else:
                    row["depth_m"] = expected["depth_m"]
                row["amplitude_passed"] = (
                    metrics["amplitude_normalized_rmse"] <= normalized_rmse_limit
                    and metrics["amplitude_max_absolute_error"]
                    <= max_absolute_error_limit
                )
                row["passed"] = row["amplitude_passed"] and (
                    not projection
                    or not require_exact_projection_depths
                    or metrics["depths_exact"]
                )
                report["comparisons"].append(row)
                _write(output_path, report)
            report["passed"] = all(row["passed"] for row in report["comparisons"])
            if not report["passed"]:
                raise AssertionError(
                    "Numerical validation failed; see per-output metrics"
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
    output_path = ROOT / "benchmarks/results/api_cleanup/validation.json"
    depths = (0.005, 0.010, 0.015)
    projection_steps = 10
    validate(config, output_path, depths=depths, projection_steps=projection_steps)
