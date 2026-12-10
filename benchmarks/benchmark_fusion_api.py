"""Public API eager/auto fusion timings; configure the IDE entry point below.

Run each mode/operation in a fresh process. First-in-process calls may reuse
existing disk compiler caches: they are not scratch-compilation measurements.
Numerical validation runs separately and never contributes to timing samples.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from holorefocus import Hologram
from holorefocus.propagation_product import compilation_diagnostics

if __package__:
    from .benchmark_python import (
        ROOT,
        BenchmarkConfig,
        _config,
        _git_metadata,
        _select_device,
        _summarize,
        _synchronizer,
        _write,
    )
else:
    from benchmark_python import (
        ROOT,
        BenchmarkConfig,
        _config,
        _git_metadata,
        _select_device,
        _summarize,
        _synchronizer,
        _write,
    )


def _configuration(config=None):
    return _config(config if config is not None else BenchmarkConfig(device="mps"))


def _sources():
    paths = [
        *sorted((ROOT / "src/holorefocus").glob("*.py")),
        Path(__file__),
        ROOT / "benchmarks/benchmark_python.py",
    ]
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def _digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def _environment(config):
    torch.set_num_threads(config.threads)
    if torch.get_num_interop_threads() != config.interop_threads:
        torch.set_num_interop_threads(config.interop_threads)
    device = _select_device(config.device)
    synchronize = _synchronizer(device)
    image = np.random.default_rng(config.seed).random(
        (config.height, config.width), dtype=np.float32
    )
    metadata = {
        "config": asdict(config),
        "git": _git_metadata(),
        "source_sha256": _sources(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
        "device": str(device),
        "actual_threads": {
            "intraop": torch.get_num_threads(),
            "interop": torch.get_num_interop_threads(),
        },
        "input_sha256": _digest(image),
        "input_shape": list(image.shape),
        "input_dtype": str(image.dtype),
        "input_strides_bytes": list(image.strides),
        "input_c_contiguous": bool(image.flags.c_contiguous),
        "compiler_cache_environment": {
            key: os.environ.get(key)
            for key in (
                "TORCHINDUCTOR_CACHE_DIR",
                "TORCHINDUCTOR_FX_GRAPH_CACHE",
                "TORCHINDUCTOR_AUTOGRAD_CACHE",
                "TRITON_CACHE_DIR",
                "TORCH_COMPILE_CACHE_DIR",
                "PYTORCH_ENABLE_MPS_FALLBACK",
            )
        },
        "compiler_cache_note": "Existing disk caches were not cleared or isolated; unset paths use PyTorch defaults.",
        "initial_compilation_diagnostics": compilation_diagnostics(),
    }
    return image, device, synchronize, metadata


def _construct(image, fusion, config, device):
    return Hologram(
        torch.from_numpy(image),
        wavelength=config.wavelength,
        pixel_pitch=config.pixel_pitch,
        padding_factor=config.padding_factor,
        fft_size="power2" if config.use_next_power_of_two else "exact",
        apodization=config.apodization,
        padding_mode=config.padding_mode,
        padding_value=config.padding_value,
        device=device,
        fusion=fusion,
    )


def _tensor_metadata(value):
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "strides_elements": list(value.stride()),
        "contiguous": value.is_contiguous(),
    }


def _depth_metadata(config, device):
    requested = np.linspace(
        config.depth_min, config.depth_max, config.depth_count, dtype=np.float64
    )
    scalar_phases = np.asarray(
        [(float(depth) / config.wavelength) * math.tau for depth in requested],
        dtype=np.float32,
    )
    phases = torch.linspace(
        (config.depth_min / config.wavelength) * math.tau,
        (config.depth_max / config.wavelength) * math.tau,
        config.depth_count,
        dtype=torch.float32,
        device=device,
    )
    labels = (phases / math.tau) * config.wavelength
    return {
        "requested_scalar_depths": requested.tolist(),
        "scalar_phases_float32": scalar_phases.tolist(),
        "projection_phases_float32": phases.detach().cpu().tolist(),
        "projection_returned_depth_labels_float32": labels.detach().cpu().tolist(),
        "note": "Scalar inputs convert to phase before float32 rounding; projection uses device float32 linspace in phase and converts selected labels back to length units.",
    }


def _engine_metadata(engine, config, device):
    core = engine.core
    if tuple(engine.original_shape) != (config.height, config.width):
        raise AssertionError("Unexpected original shape")
    geometric = [
        size + 2 * int(config.padding_factor * size)
        for size in (config.height, config.width)
    ]
    expected = (
        tuple(1 << (size - 1).bit_length() for size in geometric)
        if config.use_next_power_of_two
        else tuple(geometric)
    )
    if tuple(engine.padded_shape) != expected or core.spectrum.dtype != torch.complex64:
        raise AssertionError("Unexpected FFT shape or spectrum dtype")
    if core.spectrum.device.type != device.type:
        raise AssertionError("Requested backend was not used")
    return {
        "original_shape": list(engine.original_shape),
        "padded_shape": list(engine.padded_shape),
        "fusion": core.fusion,
        "pure_phase": bool(core._pure_phase),
        "spectrum": _tensor_metadata(core.spectrum),
        "unit_kernel": _tensor_metadata(core.unit_kernel),
    }


def _check_compilation(fusion):
    diagnostics = compilation_diagnostics()
    if fusion in ("auto", "compiled"):
        if (
            diagnostics["ready_layouts"] < 1
            or diagnostics["failures"]
            or diagnostics["auto_disabled_devices"]
            or diagnostics["capacity_failure"]
        ):
            raise AssertionError(
                f"Expected successful compiled execution: {diagnostics}"
            )
    return diagnostics


def _operation(engine, operation, depth, config):
    if operation == "resident":
        return engine.refocus(depth)
    if operation == "host":
        return engine.refocus(depth, output="numpy")
    if operation == "projection":
        return engine.minimum_amplitude_projection(
            config.depth_min,
            config.depth_max,
            steps=config.depth_count,
            batch_size=config.projection_batch_size,
            output="numpy",
        )
    raise ValueError("operation must be resident, host, or projection")


def _check_output(output, operation, config, device):
    shape = (
        (config.height, config.width, 2)
        if operation == "projection"
        else (config.height, config.width)
    )
    if tuple(output.shape) != shape:
        raise AssertionError("Unexpected output shape")
    if operation == "resident":
        if (
            not torch.is_tensor(output)
            or output.dtype != torch.float32
            or output.device.type != device.type
        ):
            raise AssertionError(
                "Expected resident float32 tensor on the requested device"
            )
        return _tensor_metadata(output)
    if not isinstance(output, np.ndarray) or output.dtype != np.float32:
        raise AssertionError("Expected float32 NumPy output")
    return {
        "shape": list(output.shape),
        "dtype": str(output.dtype),
        "strides_bytes": list(output.strides),
        "c_contiguous": bool(output.flags.c_contiguous),
    }


def benchmark(fusion, operation, output_path, config=None):
    """Time one public API mode/operation; use run_benchmarks for isolation."""
    if fusion not in ("eager", "auto", "compiled"):
        raise ValueError("fusion must be eager, auto, or compiled")
    if operation not in ("resident", "host", "projection"):
        raise ValueError("operation must be resident, host, or projection")
    config = _configuration(config)
    image, device, synchronize, report = _environment(config)
    report.update(
        fusion=fusion,
        operation=operation,
        status="constructing",
        started_utc=datetime.now(timezone.utc).isoformat(),
        warmups=[],
        measurements=[],
    )
    report["timing_scope"] = {
        "resident": "Public scalar refocus through completed GPU float32 tensor; no host readback",
        "host": "Public scalar refocus through completed float32 NumPy output, including readback",
        "projection": f"Public {config.depth_count}-depth minimum-amplitude/depth projection through completed NumPy output, batch_size {config.projection_batch_size}",
    }[operation]
    _write(output_path, report)
    synchronize()
    started = time.perf_counter_ns()
    engine = _construct(image, fusion, config, device)
    synchronize()
    report["constructor_seconds"] = (time.perf_counter_ns() - started) / 1e9
    report["constructor_scope"] = (
        "Single first-in-process constructor; spectrum/kernel preparation and input transfer; no refocus"
    )
    report["engine"] = _engine_metadata(engine, config, device)
    if fusion != "eager" and not report["engine"]["pure_phase"]:
        raise AssertionError(
            "The benchmark optics should use the compiled pure-phase path"
        )

    # Capture first public refocus separately before new_frame/warmup workloads.
    synchronize()
    started = time.perf_counter_ns()
    output = engine.refocus((config.depth_min + config.depth_max) / 2)
    synchronize()
    report["first_refocus_in_process_seconds"] = (
        time.perf_counter_ns() - started
    ) / 1e9
    report["first_refocus_scope"] = (
        "Public scalar refocus, including any lazy compilation/cache loading; existing disk caches may be reused"
    )
    report["first_refocus_output"] = _check_output(output, "resident", config, device)
    del output
    report["first_refocus_compilation_diagnostics"] = _check_compilation(fusion)
    report["depth_metadata"] = _depth_metadata(config, device)
    _write(output_path, report)

    frame_image = np.random.default_rng(config.seed + 1).random(
        image.shape, dtype=np.float32
    )
    frame_tensor = torch.from_numpy(frame_image)
    report["new_frame"] = {
        "input_sha256": _digest(frame_image),
        "warmups_seconds": [],
        "times_seconds": [],
        "scope": "Public new_frame from host tensor through completed spectrum; same optics/window/kernel; output released outside timing",
    }
    for index in range(config.warmup_trials + config.trials):
        synchronize()
        started = time.perf_counter_ns()
        frame = engine.new_frame(frame_tensor)
        synchronize()
        seconds = (time.perf_counter_ns() - started) / 1e9
        if index == 0:
            report["new_frame"]["engine"] = _engine_metadata(frame, config, device)
            report["new_frame"]["shares_kernel"] = (
                frame.core.unit_kernel.data_ptr() == engine.core.unit_kernel.data_ptr()
            )
            report["new_frame"]["independent_spectrum"] = (
                frame.core.spectrum.data_ptr() != engine.core.spectrum.data_ptr()
            )
            if (
                not report["new_frame"]["shares_kernel"]
                or not report["new_frame"]["independent_spectrum"]
            ):
                raise AssertionError(
                    "new_frame must reuse optics and prepare an independent spectrum"
                )
        del frame
        key = "warmups_seconds" if index < config.warmup_trials else "times_seconds"
        report["new_frame"][key].append(seconds)
        _write(output_path, report)
    report["new_frame"]["summary"] = _summarize(
        report["new_frame"]["times_seconds"], config
    )
    del frame_tensor, frame_image

    depths = np.linspace(
        config.depth_min, config.depth_max, config.depth_count, dtype=np.float64
    ).tolist()
    report["depth_cycle"] = depths
    report["status"] = "timing"
    for index in range(config.warmup_trials + config.trials):
        depth = depths[max(index - config.warmup_trials, 0) % len(depths)]
        synchronize()
        started = time.perf_counter_ns()
        output = _operation(engine, operation, depth, config)
        synchronize()
        seconds = (time.perf_counter_ns() - started) / 1e9
        if index == 0:
            report["output"] = _check_output(output, operation, config, device)
        del output
        trial = {
            "seconds": seconds,
            "depth": None if operation == "projection" else depth,
        }
        report["warmups" if index < config.warmup_trials else "measurements"].append(
            trial
        )
        _write(output_path, report)
        print(
            f"{fusion} {operation} {'warmup' if index < config.warmup_trials else 'trial'} "
            f"{index + 1 if index < config.warmup_trials else index + 1 - config.warmup_trials}: {seconds * 1000:.3f} ms",
            flush=True,
        )
    report["summary"] = _summarize(
        [trial["seconds"] for trial in report["measurements"]], config
    )
    report["final_compilation_diagnostics"] = _check_compilation(fusion)
    if (
        _digest(image) != report["input_sha256"]
        or _sources() != report["source_sha256"]
    ):
        raise AssertionError("Input or benchmark/package source changed during timing")
    report.update(
        status="complete", completed_utc=datetime.now(timezone.utc).isoformat()
    )
    _write(output_path, report)
    return report


def _amplitude_metrics(actual, reference):
    if (
        actual.shape != reference.shape
        or actual.dtype != np.float32
        or reference.dtype != np.float32
    ):
        raise AssertionError("Expected matching float32 amplitude arrays")
    max_error = total_error = total_reference = 0.0
    changed = 0
    finite = True
    # Chunking also handles noncontiguous projection channels without making
    # another full-size float64 image or materializing every mismatch index.
    for start in range(0, actual.shape[0], 64):
        a = np.asarray(actual[start : start + 64], dtype=np.float64)
        b = np.asarray(reference[start : start + 64], dtype=np.float64)
        delta = a - b
        finite = finite and bool(np.isfinite(a).all() and np.isfinite(b).all())
        max_error = max(max_error, float(np.max(np.abs(delta))))
        total_error += float(np.sum(delta * delta))
        total_reference += float(np.sum(b * b))
        changed += int(np.count_nonzero(a != b))
    return {
        "all_finite": finite,
        "bitwise_equal": changed == 0,
        "different_pixels": changed,
        "max_abs_error": max_error,
        "rmse": float(np.sqrt(total_error / actual.size)),
        "normalized_rmse": float(
            np.sqrt(total_error / max(total_reference, np.finfo(float).tiny))
        ),
    }


def _depth_metrics(actual, reference):
    count = 0
    maximum = 0.0
    examples = []
    for start in range(0, actual.shape[0], 64):
        a, b = actual[start : start + 64], reference[start : start + 64]
        mask = a != b
        count += int(np.count_nonzero(mask))
        maximum = max(maximum, float(np.max(np.abs(a.astype(np.float64) - b))))
        if len(examples) < 8:
            for row, column in np.argwhere(mask)[: 8 - len(examples)]:
                examples.append(
                    {
                        "row": int(row + start),
                        "column": int(column),
                        "eager_depth": float(b[row, column]),
                        "auto_depth": float(a[row, column]),
                    }
                )
    return {
        "exactly_equal": count == 0,
        "different_pixels": count,
        "different_fraction": count / actual.size,
        "max_abs_depth_difference": maximum,
        "examples": examples,
    }


def validate(output_path, config=None, *, max_normalized_rmse=1e-5, max_abs_error=1e-4):
    """Compare all eager/auto pixels separately from timings; depth differences are reported."""
    config = _configuration(config)
    image, device, synchronize, report = _environment(config)
    report.update(
        status="validating",
        scalar_results=[],
        thresholds={
            "normalized_rmse": max_normalized_rmse,
            "max_abs_error": max_abs_error,
        },
        started_utc=datetime.now(timezone.utc).isoformat(),
    )
    depths = [
        config.depth_min,
        (config.depth_min + config.depth_max) / 2,
        config.depth_max,
    ]
    _write(output_path, report)
    with tempfile.TemporaryDirectory(
        prefix="holorefocus-fusion-validation-"
    ) as directory:
        directory = Path(directory)
        eager = _construct(image, "eager", config, device)
        report["eager_engine"] = _engine_metadata(eager, config, device)
        report["depth_metadata"] = _depth_metadata(config, device)
        prepared_input_peak = float(eager.core._prepared_image.abs().max().item())
        report["prepared_input_peak"] = prepared_input_peak
        for index, depth in enumerate(depths):
            result = eager.refocus(depth, output="numpy")
            np.save(directory / f"scalar_{index}.npy", result)
            del result
        projection = _operation(eager, "projection", config.depth_min, config)
        np.save(directory / "projection.npy", projection)
        del projection, eager
        synchronize()
        auto = _construct(image, "auto", config, device)
        report["auto_engine"] = _engine_metadata(auto, config, device)
        passed = True
        for index, depth in enumerate(depths):
            result = auto.refocus(depth, output="numpy")
            reference = np.load(directory / f"scalar_{index}.npy", mmap_mode="r")
            metrics = _amplitude_metrics(result, reference)
            metrics["prepared_input_peak"] = prepared_input_peak
            metrics["max_error_over_prepared_input_peak"] = metrics[
                "max_abs_error"
            ] / max(prepared_input_peak, np.finfo(float).tiny)
            passed = (
                passed
                and metrics["all_finite"]
                and metrics["normalized_rmse"] <= max_normalized_rmse
                and metrics["max_abs_error"] <= max_abs_error
            )
            report["scalar_results"].append(
                {
                    "depth": depth,
                    **metrics,
                    "eager_sha256": _digest(reference),
                    "auto_sha256": _digest(result),
                }
            )
            del result, reference
            _write(output_path, report)
        result = _operation(auto, "projection", config.depth_min, config)
        reference = np.load(directory / "projection.npy", mmap_mode="r")
        amplitude = _amplitude_metrics(result[..., 0], reference[..., 0])
        amplitude["prepared_input_peak"] = prepared_input_peak
        amplitude["max_error_over_prepared_input_peak"] = amplitude[
            "max_abs_error"
        ] / max(prepared_input_peak, np.finfo(float).tiny)
        labels = _depth_metrics(result[..., 1], reference[..., 1])
        passed = (
            passed
            and amplitude["all_finite"]
            and amplitude["normalized_rmse"] <= max_normalized_rmse
            and amplitude["max_abs_error"] <= max_abs_error
        )
        report["projection"] = {
            "amplitude": amplitude,
            "depth_labels": labels,
            "all_finite": bool(
                np.isfinite(result).all() and np.isfinite(reference).all()
            ),
            "eager_sha256": _digest(reference),
            "auto_sha256": _digest(result),
        }
        passed = passed and report["projection"]["all_finite"]
        del result, reference, auto
    report["compilation_diagnostics"] = _check_compilation("auto")
    if (
        _sources() != report["source_sha256"]
        or _digest(image) != report["input_sha256"]
    ):
        raise AssertionError(
            "Input or benchmark/package source changed during validation"
        )
    report.update(
        status="complete" if passed else "failed",
        amplitude_thresholds_passed=bool(passed),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        depth_label_note="Depth-label discrepancies are reported separately; amplitude tolerance does not establish identical argmin labels.",
    )
    _write(output_path, report)
    if not passed:
        raise AssertionError(
            "Fusion amplitude validation exceeded the recorded thresholds"
        )
    return report


def _subprocess(function, arguments):
    source = (
        "import json; from benchmarks.benchmark_fusion_api import "
        + function
        + "; "
        + function
        + "(**json.loads("
        + repr(json.dumps(arguments))
        + "))"
    )
    subprocess.run([sys.executable, "-c", source], cwd=ROOT, check=True)


def run_benchmarks(
    output_directory=None,
    config=None,
    *,
    modes=("eager", "auto"),
    operations=("resident", "host", "projection"),
    validate_first=True,
):
    """Run validation and each public timing case sequentially in fresh processes."""
    config = _configuration(config)
    directory = Path(output_directory or ROOT / "benchmarks/results/fusion_api")
    if validate_first:
        _subprocess(
            "validate",
            {
                "output_path": str(directory / "numerical_validation.json"),
                "config": asdict(config),
            },
        )
    paths = []
    for mode in modes:
        for operation in operations:
            path = directory / f"{mode}_{operation}.json"
            _subprocess(
                "benchmark",
                {
                    "fusion": mode,
                    "operation": operation,
                    "output_path": str(path),
                    "config": asdict(config),
                },
            )
            paths.append(path)
    return paths


if __name__ == "__main__":
    config = BenchmarkConfig(
        device="mps",
        height=5000,
        width=4000,
        warmup_trials=3,
        trials=30,
        depth_count=10,
        projection_batch_size=1,
        threads=12,
        interop_threads=1,
    )
    run_benchmarks(config=config)
