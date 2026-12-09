"""Repeatable refocusing benchmark; edit the configuration below in an IDE.

Run each backend in a fresh process, with no competing builds or benchmarks.
The Python reference is a byte-for-byte snapshot of the pre-port implementation.
Image generation, initialization, warmup, and result bookkeeping are excluded
from the steady-state refocus timings. GPU work is explicitly synchronized.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any

import numpy as np

GPU_ENVIRONMENT_KEYS = (
    "HOLOREFOCUS_GPU_FFT", "HOLOREFOCUS_GPU_CROP", "HOLOREFOCUS_GPU_AXIS",
    "HOLOREFOCUS_GPU_TRANSFER", "HOLOREFOCUS_GPU_LOCAL", "HOLOREFOCUS_GPU_READBACK",
    "HOLOREFOCUS_GPU_PROJECTION",
)

try:
    import resource
except ImportError:  # Windows does not expose the Unix resource module.
    resource = None


@dataclass(frozen=True)
class BenchmarkConfig:
    height: int = 5000
    width: int = 4000
    seed: int = 20261208
    threads: int = 12
    interop_threads: int = 1
    warmup_trials: int = 3
    trials: int = 30
    depth_min: float = 0.005
    depth_max: float = 0.015
    depth_count: int = 10
    wavelength: float = 532e-9
    pixel_pitch: float = 1.07e-6
    padding_factor: float = 1.0
    use_next_power_of_two: bool = True
    apodization: str | None = "hann"
    padding_mode: str = "replicate"
    padding_value: float = 0.0
    bootstrap_samples: int = 10000
    hardware: str = "Apple M4 Max; 128 GiB RAM"


def _reference_class():
    package_dir = Path(__file__).resolve().parent / "python_reference"
    module_name = "_holorefocus_benchmark_reference"
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            module_name,
            package_dir / "__init__.py",
            submodule_search_locations=[str(package_dir)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load reference package at {package_dir}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return sys.modules[module_name].Hologram


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _optimized_class():
    if __package__:
        from .python_optimized import Hologram
    else:
        from python_optimized import Hologram
    return Hologram


def _checked_python_options(options: dict[str, Any] | None) -> dict[str, Any]:
    """Keep optimization choices from overriding the shared physical setup."""
    options = dict(options or {})
    allowed = {"fft_strategy", "first_axis", "contiguous_fft"}
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(
            f"Unsupported python_options: {', '.join(sorted(unknown))}; "
            f"allowed options are {', '.join(sorted(allowed))}"
        )
    return options


def _git_metadata() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        ).strip())
        return {"commit": commit, "working_tree_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "working_tree_dirty": None}


def _peak_rss_bytes() -> int | None:
    if resource is None:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux and other supported Unix platforms report KiB.
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _checkpoint(path: Path, report: dict[str, Any]) -> None:
    report["peak_rss_bytes"] = _peak_rss_bytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _summarize(times: list[float], config: BenchmarkConfig) -> dict[str, Any]:
    values = np.asarray(times, dtype=np.float64)
    rng = np.random.default_rng(config.seed + 1)
    bootstrap_means = values[
        rng.integers(0, values.size, size=(config.bootstrap_samples, values.size))
    ].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        "trials": len(times),
        "mean_seconds": statistics.mean(times),
        "median_seconds": statistics.median(times),
        "sample_stddev_seconds": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min_seconds": min(times),
        "max_seconds": max(times),
        "mean_95pct_ci_seconds": [float(lower), float(upper)],
        "ci_method": "seeded percentile bootstrap of individual trial means",
        "bootstrap_samples": config.bootstrap_samples,
    }


def benchmark(
    backend: str,
    output_path: str | Path,
    config: BenchmarkConfig | dict[str, Any] | None = None,
    *,
    python_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure one backend in this process and save every completed trial.

    ``backend`` is ``"python"`` for the unchanged PyTorch CPU reference,
    ``"python_gpu"`` for its automatically selected GPU, ``"rust"`` for
    Rust CPU, or ``"rust_gpu"`` for portable GPU execution. The GPU backends
    also accept a ``_host`` suffix to include output readback. The
    ``python_optimized``/``python_gpu_optimized`` variants use exact cropped
    separable FFTs, configured through ``python_options``. Use a fresh
    interpreter for every invocation so thread settings and peak RSS describe
    that backend alone. The Rust constructor receives ``threads`` explicitly.
    """
    if config is None:
        config = BenchmarkConfig()
    elif isinstance(config, dict):
        config = BenchmarkConfig(**config)
    if backend not in {
        "python", "python_gpu", "python_gpu_host", "rust", "rust_gpu", "rust_gpu_host",
        "python_optimized", "python_gpu_optimized", "python_gpu_optimized_host",
        "libtorch_gpu", "libtorch_gpu_host",
    }:
        raise ValueError("unknown benchmark backend")
    python_options = _checked_python_options(python_options)
    if python_options and "optimized" not in backend:
        raise ValueError("python_options requires an optimized PyTorch backend")
    if min(config.height, config.width, config.threads, config.interop_threads,
           config.trials, config.depth_count, config.bootstrap_samples) < 1:
        raise ValueError("dimensions, thread counts, and trial counts must be positive")
    if config.warmup_trials < 0:
        raise ValueError("warmup_trials must be non-negative")

    output_path = Path(output_path)
    reference_dir = Path(__file__).resolve().parent / "python_reference"
    report: dict[str, Any] = {
        "backend": backend,
        "status": "preparing",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "versions": {name: _version(name) for name in ("numpy", "torch", "holorefocus")},
        "git": _git_metadata(),
        "reference_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(reference_dir.glob("*.py"))
        },
        "optimized_python_sha256": hashlib.sha256(
            (reference_dir.parent / "python_optimized.py").read_bytes()
        ).hexdigest() if "optimized" in backend else None,
        "rust_source_sha256": {
            str(path.relative_to(reference_dir.parents[1])): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(reference_dir.parents[1].joinpath("rust/src").rglob("*.rs"))
        } if backend.startswith("rust") else None,
        "timing_scope": "synchronous public Hologram.refocus call, including returned output",
        "device": "cpu",
        "input_dtype": "float32",
        "complex_dtype": "complex64",
        "strategy_environment": {
            key: os.environ.get(key)
            for key in GPU_ENVIRONMENT_KEYS
        },
        "warmups": [],
        "measurements": [],
    }
    _checkpoint(output_path, report)

    try:
        image = np.random.default_rng(config.seed).random(
            (config.height, config.width), dtype=np.float32
        )
        report["input_sha256"] = hashlib.sha256(memoryview(image)).hexdigest()
        constructor_options = {
            "image": image,
            "wavelength": config.wavelength,
            "pixel_pitch": config.pixel_pitch,
            "depth": 0.0,
            "padding_factor": config.padding_factor,
            "use_next_power_of_two": config.use_next_power_of_two,
            "apodization": config.apodization,
            "padding_mode": config.padding_mode,
            "padding_value": config.padding_value,
            "device": "cpu",
        }
        synchronize = lambda: None
        if backend.startswith("python"):
            import torch

            torch.set_num_threads(config.threads)
            torch.set_num_interop_threads(config.interop_threads)
            report["actual_threads"] = {
                "intraop": torch.get_num_threads(),
                "interop": torch.get_num_interop_threads(),
            }
            constructor_options["image"] = torch.from_numpy(image)
            hologram_class = _optimized_class() if "optimized" in backend else _reference_class()
            if "optimized" in backend:
                constructor_options.update(python_options or {})
            if backend.startswith("python_gpu"):
                device = hologram_class._select_device(None)
                if device.type == "cpu":
                    raise RuntimeError("No supported PyTorch GPU is available")
                # Preserve the reference's automatic GPU selection behavior.
                constructor_options["device"] = None
                report["device"] = str(device)
                if device.type == "cuda":
                    synchronize = lambda: torch.cuda.synchronize(device)
                    report["gpu_name"] = torch.cuda.get_device_name(device)
                else:
                    synchronize = torch.mps.synchronize
                    report["gpu_name"] = "Apple GPU via MPS"
                report["timing_scope"] = (
                    "public Hologram.refocus call synchronized before and after; "
                    "output remains on GPU, as in the existing API"
                )
                if backend.endswith("_host"):
                    report["timing_scope"] = "public PyTorch refocus plus synchronized CPU NumPy readback"
        elif backend.startswith("libtorch"):
            from native.torch_backend.ctypes_backend import Session

            hologram_class = Session
            constructor_options.pop("depth")
            constructor_options.update(device="gpu", threads=config.threads, interop_threads=config.interop_threads)
            report["device"] = "mps"
            report["timing_scope"] = (
                "native LibTorch C ABI call with GPU completion and host NumPy output"
                if backend.endswith("_host") else
                "native LibTorch C ABI call with GPU completion; output retained in native engine"
            )
            native_directory = Path(__file__).resolve().parents[1] / "native/torch_backend"
            report["native_source_sha256"] = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(native_directory.iterdir()) if path.suffix in {".cpp", ".h", ".py"}
            }
            library = native_directory / "build/libholorefocus_torch.dylib"
            if library.exists():
                report["native_library_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
        else:
            from holorefocus import Hologram

            hologram_class = Hologram
            constructor_options["threads"] = config.threads
            report["requested_rust_threads"] = config.threads
            if backend.startswith("rust_gpu"):
                constructor_options["device"] = "gpu"
                report["device"] = "gpu"
                report["timing_scope"] = (
                    "public Rust refocus plus synchronized NumPy readback"
                    if backend.endswith("_host") else
                    "public Rust refocus_gpu plus completion wait; cropped output remains on GPU"
                )

        report["status"] = "constructing"
        _checkpoint(output_path, report)
        print(f"{backend}: constructing {config.height}x{config.width} hologram", flush=True)
        synchronize()
        started = time.perf_counter_ns()
        hologram = hologram_class(**constructor_options)
        synchronize()
        report["constructor_seconds"] = (time.perf_counter_ns() - started) / 1e9
        report["original_shape"] = list(hologram.original_shape)
        report["padded_shape"] = list(hologram.padded_shape)
        if "optimized" in backend:
            report["python_optimization"] = hologram.optimization_info
        if backend.startswith("libtorch"):
            report["native_info"] = hologram.info()
            report["python_torch_imported"] = "torch" in sys.modules
        if backend.startswith("rust_gpu"):
            report["gpu_info"] = hologram.gpu_info
            if report["gpu_info"] is None:
                raise AssertionError("Rust GPU benchmark did not select a hardware GPU")
        _checkpoint(output_path, report)
        print(
            f"{backend}: constructor {report['constructor_seconds']:.3f}s; "
            f"FFT shape {tuple(report['padded_shape'])}",
            flush=True,
        )

        depths = np.linspace(config.depth_min, config.depth_max, config.depth_count).tolist()
        for phase, count, key in (
            ("warmup", config.warmup_trials, "warmups"),
            ("measured", config.trials, "measurements"),
        ):
            report["status"] = phase
            _checkpoint(output_path, report)
            for trial in range(count):
                depth = depths[trial % len(depths)]
                synchronize()
                started = time.perf_counter_ns()
                if backend == "libtorch_gpu":
                    hologram.refocus_resident(depth)
                    result = None
                elif backend == "libtorch_gpu_host":
                    result = hologram.refocus_host(depth)
                elif backend == "rust_gpu":
                    result = hologram.refocus_gpu(depth)
                    result.synchronize()
                else:
                    result = hologram.refocus(depth)
                    if backend.startswith("python_gpu") and backend.endswith("_host"):
                        result = result.cpu().numpy()
                synchronize()
                seconds = (time.perf_counter_ns() - started) / 1e9
                shape = list(hologram.original_shape if result is None else result.shape)
                if shape != [config.height, config.width]:
                    raise AssertionError(f"Unexpected output shape {shape}")
                del result
                report[key].append({"trial": trial + 1, "depth_m": depth, "seconds": seconds})
                _checkpoint(output_path, report)
                print(f"{backend}: {phase} {trial + 1}/{count}: {seconds:.6f}s", flush=True)

        report["summary"] = _summarize(
            [trial["seconds"] for trial in report["measurements"]], config
        )
        report["status"] = "complete"
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        _checkpoint(output_path, report)
        summary = report["summary"]
        print(
            f"{backend}: mean {summary['mean_seconds']:.6f}s, "
            f"95% CI {summary['mean_95pct_ci_seconds']}; saved {output_path}",
            flush=True,
        )
        return report
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        _checkpoint(output_path, report)
        raise


if __name__ == "__main__":
    # Change these values in your IDE, and run each backend in a fresh process.
    backend = "rust_gpu"
    config = BenchmarkConfig()
    # Applies only to an optimized PyTorch backend; configure in your IDE.
    python_options = None  # e.g. {"first_axis": "y", "contiguous_fft": True}
    output_name = {
        "python": "python_baseline.json",
        "python_gpu": "python_gpu_current.json",
        "python_gpu_host": "python_gpu_host.json",
        "rust": "rust_cpu.json",
        "rust_gpu": "rust_gpu.json",
        "rust_gpu_host": "rust_gpu_host.json",
        "python_optimized": "python_cpu_pruned.json",
        "python_gpu_optimized": "python_gpu_pruned.json",
        "python_gpu_optimized_host": "python_gpu_pruned_host.json",
        "libtorch_gpu": "libtorch_gpu.json",
        "libtorch_gpu_host": "libtorch_gpu_host.json",
    }[backend]
    output_path = Path(__file__).resolve().parent / "results" / output_name
    benchmark(backend, output_path, config, python_options=python_options)
