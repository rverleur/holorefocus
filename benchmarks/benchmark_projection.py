"""Synchronized host-ready projection timings; configure in an IDE below.

Run one backend per fresh process, without overlapping builds or GPU work.
The Rust readback case retains the original per-plane CPU reduction, while
the device case transfers only the final amplitude/depth projection.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np

if __package__:
    from .benchmark_refocus import BenchmarkConfig, _checkpoint, _git_metadata, _optimized_class, _summarize, _version
else:
    from benchmark_refocus import BenchmarkConfig, _checkpoint, _git_metadata, _optimized_class, _summarize, _version


def _rust_depths(minimum, maximum, steps):
    """Mirror core::linspace's endpoint-preserving float32 contract."""
    minimum, maximum = np.float32(minimum), np.float32(maximum)
    if steps == 1:
        return [float(minimum)]
    increment = np.float32(np.float32(maximum - minimum) / np.float32(steps - 1))
    return [float(
        np.float32(minimum + np.float32(increment * np.float32(index)))
        if index < steps // 2 else
        np.float32(maximum - np.float32(increment * np.float32(steps - index - 1)))
    ) for index in range(steps)]


def _compare(actual, reference_path):
    reference = np.load(reference_path, mmap_mode="r", allow_pickle=False)
    if reference.shape != actual.shape or reference.dtype != np.float32:
        raise AssertionError("Projection reference must have matching shape and float32 dtype")
    error_squared = reference_squared = max_error = 0.0
    mismatch_count = 0
    amplitude_mismatch_count = 0
    for start in range(0, actual.shape[0], 128):
        expected = np.asarray(reference[start:start + 128], dtype=np.float64)
        received = np.asarray(actual[start:start + 128], dtype=np.float64)
        if not np.isfinite(expected).all():
            raise AssertionError("Projection reference is not finite")
        difference = received[..., 0] - expected[..., 0]
        error_squared += float(np.sum(difference * difference))
        reference_squared += float(np.sum(expected[..., 0] ** 2))
        max_error = max(max_error, float(np.max(np.abs(difference))))
        mismatch_count += int(np.count_nonzero(received[..., 1] != expected[..., 1]))
        amplitude_mismatch_count += int(np.count_nonzero(difference))
    normalized_rmse = float(np.sqrt(error_squared / max(reference_squared, np.finfo(float).tiny)))
    return {
        "amplitude_normalized_rmse": normalized_rmse,
        "amplitude_max_absolute_error": max_error,
        "depth_mismatch_pixels": mismatch_count,
        "depth_mismatch_fraction": mismatch_count / (actual.shape[0] * actual.shape[1]),
        # Tiny amplitude differences can select different nearly tied depths;
        # preserve this exact count instead of silently relaxing depth parity.
        "amplitude_passed": normalized_rmse <= 1e-4 and max_error <= 1e-3,
        "depths_exact": mismatch_count == 0,
        "amplitude_mismatch_pixels": amplitude_mismatch_count,
        "outputs_exact": mismatch_count == 0 and amplitude_mismatch_count == 0,
    }


def benchmark(
    backend, output_path, config=None, *, batch_size=1,
    reference_path=None, output_array_path=None,
    require_exact=False,
):
    """Measure 10-depth projections by default; all modes return NumPy H×W×2.

    Backends: python_gpu_optimized, rust_gpu_readback, rust_gpu_device.
    config.depth_count is the number of planes per projection. batch_size=1
    avoids allocating many padded 16384² planes in the PyTorch comparison.
    Optional reference/output arrays belong in temporary storage, not reports.
    require_exact checks identical values in both float32 channels against a reference.
    """
    if config is None:
        config = BenchmarkConfig()
    elif isinstance(config, dict):
        config = BenchmarkConfig(**config)
    if backend not in {"python_gpu_optimized", "rust_gpu_readback", "rust_gpu_device"}:
        raise ValueError("Unknown projection benchmark backend")
    if require_exact and reference_path is None:
        raise ValueError("require_exact needs reference_path")
    if min(config.height, config.width, config.threads, config.interop_threads,
           config.trials, config.depth_count, config.bootstrap_samples, batch_size) < 1:
        raise ValueError("Dimensions, thread counts, trial counts and batch_size must be positive")
    if config.warmup_trials < 0 or not np.isfinite([config.depth_min, config.depth_max]).all():
        raise ValueError("Warmups must be nonnegative and depths finite")
    root = Path(__file__).resolve().parents[1]
    output_path = Path(output_path)
    previous_mode = os.environ.get("HOLOREFOCUS_GPU_PROJECTION")
    if backend.startswith("rust"):
        os.environ["HOLOREFOCUS_GPU_PROJECTION"] = backend.removeprefix("rust_gpu_")
    sources = [
        Path(__file__).resolve(), root / "benchmarks/python_optimized.py",
        root / "rust/src/gpu.rs", root / "rust/src/core.rs", root / "rust/src/python.rs",
        *root.joinpath("rust/src/gpu").glob("*.rs"),
        *root.joinpath("benchmarks/python_reference").glob("*.py"),
    ]
    report = {
        "backend": backend, "status": "preparing",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config), "projection_steps": config.depth_count,
        "batch_size": batch_size, "python": sys.version,
        "require_exact": require_exact,
        "python_executable": sys.executable, "platform": platform.platform(),
        "machine": platform.machine(), "git": _git_metadata(),
        "versions": {name: _version(name) for name in ("numpy", "torch", "holorefocus")},
        "input_dtype": "float32", "complex_dtype": "complex64",
        "timing_scope": "public minimum_amplitude_projection, synchronized GPU completion and final NumPy amplitude/depth output; constructor and validation excluded",
        "source_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(set(sources))
        },
        "strategy_environment": {
            key: os.environ.get(key) for key in (
                "HOLOREFOCUS_GPU_FFT", "HOLOREFOCUS_GPU_CROP", "HOLOREFOCUS_GPU_AXIS",
                "HOLOREFOCUS_GPU_TRANSFER", "HOLOREFOCUS_GPU_LOCAL", "HOLOREFOCUS_GPU_PROJECTION",
                "HOLOREFOCUS_GPU_READBACK",
            )
        },
        "warmups": [], "measurements": [],
    }
    _checkpoint(output_path, report)
    try:
        image = np.random.default_rng(config.seed).random((config.height, config.width), dtype=np.float32)
        report["input_sha256"] = hashlib.sha256(memoryview(image)).hexdigest()
        options = dict(
            image=image, wavelength=config.wavelength, pixel_pitch=config.pixel_pitch,
            padding_factor=config.padding_factor, use_next_power_of_two=config.use_next_power_of_two,
            apodization=config.apodization, padding_mode=config.padding_mode,
            padding_value=config.padding_value, depth=0.0,
        )
        synchronize = lambda: None
        if backend == "python_gpu_optimized":
            import torch

            torch.set_num_threads(config.threads)
            torch.set_num_interop_threads(config.interop_threads)
            cls = _optimized_class()
            device = cls._select_device(None)
            if device.type == "cpu":
                raise RuntimeError("No supported PyTorch GPU is available")
            synchronize = torch.mps.synchronize if device.type == "mps" else lambda: torch.cuda.synchronize(device)
            options.update(image=torch.from_numpy(image), device=device)
            report["device"] = str(device)
            report["actual_threads"] = dict(intraop=torch.get_num_threads(), interop=torch.get_num_interop_threads())
            report["depth_sequence_m"] = torch.linspace(
                config.depth_min, config.depth_max, config.depth_count,
                device=device, dtype=torch.float32,
            ).cpu().tolist()
        else:
            from holorefocus import Hologram

            cls = Hologram
            options.update(device="gpu", threads=config.threads)
            report["device"] = "gpu"
            report["requested_rust_threads"] = config.threads
            report["depth_sequence_m"] = _rust_depths(config.depth_min, config.depth_max, config.depth_count)
        synchronize()
        started = time.perf_counter_ns()
        engine = cls(**options)
        synchronize()
        report["constructor_seconds"] = (time.perf_counter_ns() - started) / 1e9
        report["original_shape"] = list(engine.original_shape)
        report["padded_shape"] = list(engine.padded_shape)
        if backend.startswith("rust"):
            report["gpu_info"] = engine.gpu_info
        else:
            report["python_optimization"] = engine.optimization_info
        for phase, count in (("warmups", config.warmup_trials), ("measurements", config.trials)):
            report["status"] = phase
            for trial in range(count):
                synchronize()
                started = time.perf_counter_ns()
                result = engine.minimum_amplitude_projection(
                    config.depth_min, config.depth_max, steps=config.depth_count, batch_size=batch_size,
                )
                synchronize()
                seconds = (time.perf_counter_ns() - started) / 1e9
                if not isinstance(result, np.ndarray) or result.dtype != np.float32 or result.shape != (config.height, config.width, 2):
                    raise AssertionError("Projection must return a float32 NumPy (H,W,2) array")
                report[phase].append({"trial": trial + 1, "seconds": seconds})
                _checkpoint(output_path, report)
                print(f"{backend}: {phase} {trial + 1}/{count}: {seconds:.6f}s", flush=True)
        if not np.isfinite(result).all():
            raise AssertionError("Projection contains nonfinite values")
        report["output_finite"] = True
        report["projection_shape"] = list(result.shape)
        report["output_sha256"] = hashlib.sha256(memoryview(np.ascontiguousarray(result))).hexdigest()
        if reference_path is not None:
            report["validation"] = _compare(result, reference_path)
            if not report["validation"]["amplitude_passed"]:
                raise AssertionError("Projection amplitude validation failed")
            if require_exact and not report["validation"]["outputs_exact"]:
                raise AssertionError("Projection amplitude/depth output differs from exact reference")
        if output_array_path is not None:
            np.save(output_array_path, result, allow_pickle=False)
        report["summary"] = _summarize([row["seconds"] for row in report["measurements"]], config)
        report["status"] = "complete"
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        _checkpoint(output_path, report)
        print(f"{backend}: mean {report['summary']['mean_seconds']:.6f}s; saved {output_path}", flush=True)
        return report
    except BaseException as error:
        report.update(status="failed", error=str(error), traceback=traceback.format_exc())
        _checkpoint(output_path, report)
        raise
    finally:
        if previous_mode is None:
            os.environ.pop("HOLOREFOCUS_GPU_PROJECTION", None)
        else:
            os.environ["HOLOREFOCUS_GPU_PROJECTION"] = previous_mode


if __name__ == "__main__":
    backend = "rust_gpu_device"
    config = BenchmarkConfig(depth_count=10, warmup_trials=3, trials=30)
    batch_size = 1
    output_path = Path(__file__).resolve().parent / "results" / f"projection_{backend}.json"
    benchmark(backend, output_path, config, batch_size=batch_size)
