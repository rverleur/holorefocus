"""Repeatable Python refocusing timings; configure the IDE entry point below.

Each backend/operation runs in a fresh process. Constructor, warmup, validation,
and result bookkeeping are excluded from measured public API calls.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import platform
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BenchmarkConfig:
    height: int = 5000
    width: int = 4000
    seed: int = 20261208
    device: str = "gpu"
    threads: int = 12
    interop_threads: int = 1
    warmup_trials: int = 3
    trials: int = 30
    depth_min: float = 0.005
    depth_max: float = 0.015
    depth_count: int = 10
    projection_batch_size: int = 1
    wavelength: float = 532e-9
    pixel_pitch: float = 1.07e-6
    padding_factor: float = 1.0
    use_next_power_of_two: bool = True
    apodization: str | None = "hann"
    padding_mode: str = "replicate"
    padding_value: float = 0.0
    bootstrap_samples: int = 10000
    hardware: str = "Apple M4 Max; 128 GiB RAM"


def _config(value=None):
    config = (
        BenchmarkConfig(**value)
        if isinstance(value, dict)
        else value or BenchmarkConfig()
    )
    integers = (
        config.height,
        config.width,
        config.seed,
        config.threads,
        config.interop_threads,
        config.trials,
        config.depth_count,
        config.projection_batch_size,
        config.bootstrap_samples,
    )
    if any(not isinstance(value, int) or isinstance(value, bool) for value in integers):
        raise ValueError("Dimensions, seed, thread and trial counts must be integers")
    if (
        min(
            config.height,
            config.width,
            config.threads,
            config.interop_threads,
            config.trials,
            config.depth_count,
            config.projection_batch_size,
            config.bootstrap_samples,
        )
        < 1
    ):
        raise ValueError(
            "Dimensions, thread counts, trial counts and batch size must be positive"
        )
    if (
        config.seed < 0
        or not isinstance(config.warmup_trials, int)
        or isinstance(config.warmup_trials, bool)
        or config.warmup_trials < 0
    ):
        raise ValueError("Seed and warmup_trials must be nonnegative integers")
    if not np.isfinite([config.depth_min, config.depth_max]).all():
        raise ValueError("Depths must be finite")
    return config


def _write(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _git_metadata():
    try:
        return {
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "working_tree_dirty": bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=ROOT, text=True
                ).strip()
            ),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "working_tree_dirty": None}


def _load_reference(directory, manifest_path, name):
    manifest = json.loads(manifest_path.read_text())
    for filename, digest in manifest["sha256"].items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"Frozen reference changed: {filename}")
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name,
            directory / "__init__.py",
            submodule_search_locations=[str(directory)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].Hologram


def _reference_class():
    return _load_reference(
        ROOT / "benchmarks/python_reference",
        ROOT / "benchmarks/reference_manifest.json",
        "_holorefocus_original_benchmark",
    )


def _padding_reference_class():
    return _load_reference(
        ROOT / "benchmarks/padding_reference",
        ROOT / "benchmarks/padding_reference/manifest.json",
        "_holorefocus_preparation_reference",
    )


def _class(backend):
    if backend == "reference":
        return _reference_class()
    if backend == "reference_bdf2":
        return _padding_reference_class()
    if backend == "current":
        from holorefocus import Hologram

        return Hologram
    raise ValueError("backend must be 'reference', 'reference_bdf2', or 'current'")


def _select_device(request):
    if request == "gpu":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError(
            "This benchmark requires a supported GPU; no CPU fallback is allowed"
        )
    device = torch.device(request)
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("Benchmark synchronization supports CPU, CUDA and MPS only")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is unavailable")
    return device


def _synchronizer(device):
    if device.type == "cuda":
        return lambda: torch.cuda.synchronize(device)
    if device.type == "mps":
        return torch.mps.synchronize
    return lambda: None


def _metadata(backend, config):
    cls = _class(backend)
    directory = Path(inspect.getfile(cls)).resolve().parent
    versions = {}
    for package in ("numpy", "torch", "holorefocus"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "backend": backend,
        "config": asdict(config),
        "git": _git_metadata(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "versions": versions,
        "package_directory": str(directory),
        "package_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.glob("*.py"))
        },
        "reference_manifest": json.loads(
            (
                ROOT / "benchmarks/padding_reference/manifest.json"
                if backend == "reference_bdf2"
                else ROOT / "benchmarks/reference_manifest.json"
            ).read_text()
        ),
        "harness_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT / "benchmarks").glob("*.py"))
        },
        "input_dtype": "float32",
        "complex_dtype": "complex64",
    }


def _fft_options(config, backend):
    """Keep historical benchmark domains explicit for each API generation."""
    if backend == "current":
        return {"fft_size": "power2" if config.use_next_power_of_two else "exact"}
    return {"use_next_power_of_two": config.use_next_power_of_two}


def _prepare(backend, config):
    # Thread settings belong to this isolated benchmark process, not the package.
    torch.set_num_threads(config.threads)
    if torch.get_num_interop_threads() != config.interop_threads:
        torch.set_num_interop_threads(config.interop_threads)
    device = _select_device(config.device)
    synchronize = _synchronizer(device)
    image = np.random.default_rng(config.seed).random(
        (config.height, config.width), dtype=np.float32
    )
    metadata = {
        "input_sha256": hashlib.sha256(memoryview(image)).hexdigest(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else ("Apple GPU via MPS" if device.type == "mps" else None),
        "actual_threads": {
            "intraop": torch.get_num_threads(),
            "interop": torch.get_num_interop_threads(),
        },
    }
    cls = _class(backend)
    synchronize()
    started = time.perf_counter_ns()
    engine = cls(
        image=torch.from_numpy(image),
        wavelength=config.wavelength,
        pixel_pitch=config.pixel_pitch,
        padding_factor=config.padding_factor,
        **_fft_options(config, backend),
        apodization=config.apodization,
        padding_mode=config.padding_mode,
        padding_value=config.padding_value,
        device=device,
    )
    synchronize()
    metadata["constructor_seconds"] = (time.perf_counter_ns() - started) / 1e9
    metadata["construction_scope"] = (
        "preprocessing, cached spectrum/kernel preparation, and initial zero-depth refocus"
        if backend == "reference"
        else "preprocessing and cached spectrum/kernel preparation only; no initial refocus"
    )
    prepared = engine.core if backend == "current" else engine
    metadata["original_shape"] = list(engine.original_shape)
    metadata["padded_shape"] = list(engine.padded_shape)
    metadata["actual_device"] = str(prepared.spectrum.device)
    metadata["algorithm"] = (
        "cached spectrum; full torch.fft.ifft2; magnitude then crop"
        if backend == "reference"
        else "cached spectrum; dimensionless carrier-removed propagation for current; x-first inverse FFT; crop x; strided y inverse FFT; crop y then magnitude"
    )
    metadata["actual_dtype"] = str(prepared.spectrum.real.dtype)
    metadata["actual_complex_dtype"] = str(prepared.spectrum.dtype)
    if (
        metadata["actual_dtype"] != "torch.float32"
        or metadata["actual_complex_dtype"] != "torch.complex64"
    ):
        raise AssertionError("Expected float32/complex64 preparation")
    if hasattr(engine, "optimization_info"):
        metadata["optimization"] = engine.optimization_info
    return engine, synchronize, metadata


def _host_refocus(engine, backend, depth):
    if backend != "reference":
        return engine.refocus(depth, output="numpy")
    return engine.refocus(depth).detach().cpu().numpy()


def _projection(engine, backend, config):
    options = {"steps": config.depth_count, "batch_size": config.projection_batch_size}
    if backend != "reference":
        options["output"] = "numpy"
    return engine.minimum_amplitude_projection(
        config.depth_min, config.depth_max, **options
    )


def _summarize(times, config):
    values = np.asarray(times, dtype=np.float64)
    rng = np.random.default_rng(config.seed + 1)
    means = values[
        rng.integers(0, len(values), size=(config.bootstrap_samples, len(values)))
    ].mean(axis=1)
    return {
        "trials": len(times),
        "mean_seconds": statistics.mean(times),
        "median_seconds": statistics.median(times),
        "sample_stddev_seconds": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min_seconds": min(times),
        "max_seconds": max(times),
        "mean_95pct_ci_seconds": np.quantile(means, [0.025, 0.975]).tolist(),
        "ci_method": "seeded percentile bootstrap of individual trial means",
        "bootstrap_samples": config.bootstrap_samples,
    }


def _sampling_metadata(engine, config, depths, *, projection_steps=None):
    """Record the actual device float32 samples, outside measured API calls."""
    depths = [float(depth) for depth in depths]
    steps = config.depth_count if projection_steps is None else projection_steps
    current = hasattr(engine, "core")
    report = {
        "depth_sampling_model": "dimensionless_phase_float32"
        if current
        else "dimensional_depth_float32",
        "refocus_requested_depths_m": depths,
        "projection_requested_bounds_m": [config.depth_min, config.depth_max],
    }
    if current:
        phases = torch.tensor(
            [(depth / config.wavelength) * math.tau for depth in depths],
            device=engine.device,
            dtype=torch.float32,
        )
        projection_phases = torch.linspace(
            (config.depth_min / config.wavelength) * math.tau,
            (config.depth_max / config.wavelength) * math.tau,
            steps,
            device=engine.device,
            dtype=torch.float32,
        )
        report["refocus_phase_float32_rad"] = phases.cpu().tolist()
        report["projection_phase_float32_rad"] = projection_phases.cpu().tolist()
        # Match the dimensional wrapper's device operations and their rounding.
        projection_depths = (projection_phases / math.tau) * config.wavelength
    else:
        report["refocus_float32_depths_m"] = [
            float(np.float32(depth)) for depth in depths
        ]
        projection_depths = torch.linspace(
            config.depth_min,
            config.depth_max,
            steps,
            device=engine.device,
            dtype=torch.float32,
        )
        report["projection_legacy_float32_depths_m"] = projection_depths.cpu().tolist()
    report["projection_result_depths_m"] = projection_depths.cpu().tolist()
    return report


def _require_legacy_depth_sampling():
    """Keep historical strict comparisons from claiming current phase equivalence."""
    if hasattr(_class("current"), "_phase_distances"):
        raise ValueError(
            "This strict legacy validator assumes dimensional float32 depth sampling. "
            "The current carrier-removed core samples float32 phase distances instead; "
            "use benchmarks.validate_dimensionless.validate for current accuracy checks "
            "against independent float64 physics."
        )


def benchmark(backend, operation, output_path, config=None):
    """Measure reference/reference_bdf2/current and resident/host/projection."""
    config = _config(config)
    if operation not in {"resident", "host", "projection"}:
        raise ValueError("operation must be resident, host, or projection")
    report = _metadata(backend, config)
    report.update(
        operation=operation,
        status="preparing",
        started_utc=datetime.now(timezone.utc).isoformat(),
        warmups=[],
        measurements=[],
    )
    report["timing_scope"] = {
        "resident": "public refocus returning a tensor on the selected device; synchronized completion; no host transfer",
        "host": "public refocus and completed float32 NumPy output, including host transfer",
        "projection": "public minimum projection over all depths, completed float32 NumPy amplitude/depth output",
    }[operation]
    _write(output_path, report)
    try:
        engine, synchronize, prepared = _prepare(backend, config)
        report.update(prepared)
        depths = np.linspace(
            config.depth_min, config.depth_max, config.depth_count
        ).tolist()
        report.update(_sampling_metadata(engine, config, depths))
        report["depth_sequence_m"] = (
            report["projection_result_depths_m"]
            if operation == "projection"
            else depths
        )
        for phase, count in (
            ("warmups", config.warmup_trials),
            ("measurements", config.trials),
        ):
            report["status"] = phase
            for trial in range(count):
                depth = depths[trial % len(depths)]
                synchronize()
                started = time.perf_counter_ns()
                if operation == "resident":
                    result = engine.refocus(depth)
                elif operation == "host":
                    result = _host_refocus(engine, backend, depth)
                else:
                    result = _projection(engine, backend, config)
                synchronize()
                seconds = (time.perf_counter_ns() - started) / 1e9
                expected_shape = (
                    (config.height, config.width, 2)
                    if operation == "projection"
                    else (config.height, config.width)
                )
                if tuple(result.shape) != expected_shape:
                    raise AssertionError("Unexpected output shape")
                if operation == "resident":
                    if (
                        not isinstance(result, torch.Tensor)
                        or result.dtype != torch.float32
                        or result.device != engine.device
                    ):
                        raise AssertionError(
                            "Resident result must be float32 on the selected device"
                        )
                elif not isinstance(result, np.ndarray) or result.dtype != np.float32:
                    raise AssertionError("Host result must be a float32 NumPy array")
                row = {"trial": trial + 1, "seconds": seconds}
                if operation != "projection":
                    row["depth_m"] = depth
                report[phase].append(row)
                _write(output_path, report)
                print(
                    f"{backend}/{operation}: {phase} {trial + 1}/{count}: {seconds:.6f}s",
                    flush=True,
                )
        # Validation/readback below are deliberately outside every timed call.
        last = result.detach().cpu().numpy() if torch.is_tensor(result) else result
        if not np.isfinite(last).all():
            raise AssertionError("Output contains nonfinite values")
        report["last_output_finite"] = True
        report["last_output_sha256"] = hashlib.sha256(
            memoryview(np.ascontiguousarray(last))
        ).hexdigest()
        report["summary"] = _summarize(
            [row["seconds"] for row in report["measurements"]], config
        )
        report.update(
            status="complete", completed_utc=datetime.now(timezone.utc).isoformat()
        )
        _write(output_path, report)
        return report
    except BaseException as error:
        report.update(
            status="failed", error=str(error), traceback=traceback.format_exc()
        )
        _write(output_path, report)
        raise


def run_benchmarks(
    config=None,
    output_directory=None,
    *,
    backends=("reference", "current"),
    operations=("resident", "host", "projection"),
):
    """Run each comparison case sequentially in a new Python interpreter."""
    config = _config(config)
    directory = Path(
        output_directory or ROOT / "benchmarks/results/api_cleanup"
    ).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    reports = []
    code = "import json,sys; from benchmarks.benchmark_python import benchmark; benchmark(**json.load(sys.stdin))"
    for backend in backends:
        for operation in operations:
            output_path = directory / f"{backend}_{operation}.json"
            payload = dict(
                backend=backend,
                operation=operation,
                output_path=str(output_path),
                config=asdict(config),
            )
            subprocess.run(
                [sys.executable, "-c", code],
                input=json.dumps(payload),
                text=True,
                cwd=ROOT,
                check=True,
            )
            reports.append(json.loads(output_path.read_text()))
    signatures = {
        (report["input_sha256"], tuple(report["padded_shape"]), report["actual_device"])
        for report in reports
    }
    if len(signatures) != 1:
        raise AssertionError(
            "Benchmark cases did not use matching input, padded shape and device"
        )
    return reports


if __name__ == "__main__":
    config = BenchmarkConfig()
    output_directory = ROOT / "benchmarks/results/api_cleanup"
    run_benchmarks(config, output_directory)
