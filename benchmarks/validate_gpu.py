"""Full-resolution GPU correctness comparison; configure and run from an IDE.

Each backend runs sequentially in its own fresh process, so CPU and GPU engine
buffers never overlap. Temporary NumPy outputs permit comparisons after those
processes exit; only metrics and provenance are retained in the final JSON.
This script checks numerical agreement and does not measure performance.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import traceback
from typing import Any

import numpy as np

if __package__:
    from .benchmark_refocus import BenchmarkConfig, _checked_python_options, _git_metadata, _optimized_class, _reference_class
else:
    from benchmark_refocus import BenchmarkConfig, _checked_python_options, _git_metadata, _optimized_class, _reference_class


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _export_backend(payload: dict[str, Any]) -> None:
    """Child-process entry point used by validate; no command-line parser."""
    config = BenchmarkConfig(**payload["config"])
    backend = payload["backend"]
    directory = Path(payload["directory"])
    depths = payload["depths"]
    python_options = _checked_python_options(payload.get("python_options"))
    reference_dir = Path(__file__).resolve().parent / "python_reference"
    image = np.random.default_rng(config.seed).random(
        (config.height, config.width), dtype=np.float32
    )
    metadata: dict[str, Any] = {
        "backend": backend,
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "versions": {name: _version(name) for name in ("numpy", "torch", "holorefocus")},
        "input_sha256": hashlib.sha256(memoryview(image)).hexdigest(),
        "reference_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(reference_dir.glob("*.py"))
        },
        "outputs": [],
    }
    options = dict(
        wavelength=config.wavelength,
        pixel_pitch=config.pixel_pitch,
        depth=0.0,
        padding_factor=config.padding_factor,
        use_next_power_of_two=config.use_next_power_of_two,
        apodization=config.apodization,
        padding_mode=config.padding_mode,
        padding_value=config.padding_value,
    )
    synchronize = lambda: None
    if backend in {"python_gpu", "python_gpu_optimized"}:
        import torch

        torch.set_num_threads(config.threads)
        torch.set_num_interop_threads(config.interop_threads)
        hologram_class = _optimized_class() if backend == "python_gpu_optimized" else _reference_class()
        if backend == "python_gpu_optimized":
            options.update(python_options)
            metadata["python_options"] = python_options
            metadata["optimized_python_sha256"] = hashlib.sha256(
                (reference_dir.parent / "python_optimized.py").read_bytes()
            ).hexdigest()
        device = hologram_class._select_device(None)
        if device.type == "cpu":
            raise RuntimeError("Full GPU validation requires a supported PyTorch GPU")
        if device.type == "cuda":
            synchronize = lambda: torch.cuda.synchronize(device)
            metadata["gpu_name"] = torch.cuda.get_device_name(device)
        else:
            synchronize = torch.mps.synchronize
            metadata["gpu_name"] = "Apple GPU via MPS"
        hologram = hologram_class(image=torch.from_numpy(image), device=device, **options)
        metadata["device"] = str(device)
        if backend == "python_gpu_optimized":
            metadata["python_optimization"] = hologram.optimization_info
    elif backend in {"rust_cpu", "rust_gpu"}:
        from holorefocus import Hologram

        device = "gpu" if backend == "rust_gpu" else "cpu"
        hologram = Hologram(image=image, device=device, threads=config.threads, **options)
        metadata["device"] = device
        if backend == "rust_gpu":
            metadata["gpu_info"] = hologram.gpu_info
    else:
        raise ValueError(f"Unknown backend: {backend}")
    synchronize()
    metadata["original_shape"] = list(hologram.original_shape)
    metadata["padded_shape"] = list(hologram.padded_shape)
    for index, depth in enumerate(depths):
        if backend == "rust_gpu":
            resident = hologram.refocus_gpu(depth)
            resident.synchronize()
            output = resident.to_numpy()
            del resident
        else:
            output = hologram.refocus(depth)
            synchronize()
            if backend in {"python_gpu", "python_gpu_optimized"}:
                output = output.detach().cpu().numpy()
        output = np.asarray(output)
        if output.dtype != np.float32 or output.shape != (config.height, config.width):
            raise AssertionError(f"Unexpected {backend} output {output.dtype}, {output.shape}")
        filename = f"{backend}_{index}.npy"
        np.save(directory / filename, output, allow_pickle=False)
        metadata["outputs"].append({"depth_m": depth, "filename": filename})
        del output
        print(f"{backend}: saved synchronized validation output at {depth:g} m", flush=True)
    _write_report(directory / f"{backend}.json", metadata)


def _metrics(actual_path: Path, reference_path: Path) -> dict[str, Any]:
    actual = np.load(actual_path, mmap_mode="r", allow_pickle=False)
    reference = np.load(reference_path, mmap_mode="r", allow_pickle=False)
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise AssertionError("Backend output shapes or dtypes differ")
    squared_error = 0.0
    squared_reference = 0.0
    max_absolute_error = 0.0
    for start in range(0, actual.shape[0], 128):
        actual_block = np.asarray(actual[start:start + 128], dtype=np.float64)
        reference_block = np.asarray(reference[start:start + 128], dtype=np.float64)
        if not np.isfinite(actual_block).all() or not np.isfinite(reference_block).all():
            return {"finite": False, "rmse": None, "normalized_rmse": None, "max_absolute_error": None}
        difference = actual_block - reference_block
        squared_error += float(np.sum(difference * difference, dtype=np.float64))
        squared_reference += float(np.sum(reference_block * reference_block, dtype=np.float64))
        max_absolute_error = max(max_absolute_error, float(np.max(np.abs(difference))))
    rmse = float(np.sqrt(squared_error / actual.size))
    reference_rms = float(np.sqrt(squared_reference / actual.size))
    return {
        "finite": True,
        "rmse": rmse,
        "reference_rms": reference_rms,
        "normalized_rmse": rmse / max(reference_rms, np.finfo(np.float32).tiny),
        "max_absolute_error": max_absolute_error,
    }


def validate(
    config: BenchmarkConfig,
    depths: tuple[float, ...],
    output: Path,
    *,
    normalized_rmse_limit: float = 1e-4,
    max_absolute_error_limit: float = 1e-3,
    include_python_optimized: bool = False,
    python_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check native backends and optionally the optimized PyTorch GPU path.

    ``python_options`` configures the optimized class only. Each enabled backend
    still runs in a separate process with identical input and FFT dimensions.
    """
    output = Path(output)
    if not depths:
        raise ValueError("Provide at least one validation depth")
    python_options = _checked_python_options(python_options)
    if python_options and not include_python_optimized:
        raise ValueError("python_options requires include_python_optimized=True")
    report: dict[str, Any] = {
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "depths_m": list(depths),
        "git": _git_metadata(),
        "normalized_rmse_limit": normalized_rmse_limit,
        "max_absolute_error_limit": max_absolute_error_limit,
        "backend_process_isolation": True,
        "include_python_optimized": include_python_optimized,
        "python_options": dict(python_options or {}),
        "backends": {},
        "comparisons": [],
    }
    _write_report(output, report)
    try:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="gpu-validation-", dir=output.parent) as temporary:
            directory = Path(temporary).resolve()
            child_code = (
                "import json, sys; "
                "from benchmarks.validate_gpu import _export_backend; "
                "_export_backend(json.load(sys.stdin))"
            )
            backends = ["rust_cpu", "rust_gpu", "python_gpu"]
            if include_python_optimized:
                backends.append("python_gpu_optimized")
            for backend in backends:
                payload = {
                    "backend": backend,
                    "directory": str(directory),
                    "config": asdict(config),
                    "depths": list(depths),
                    "python_options": dict(python_options or {}) if backend == "python_gpu_optimized" else {},
                }
                subprocess.run(
                    [sys.executable, "-c", child_code],
                    input=json.dumps(payload), text=True, cwd=root, check=True,
                )
                metadata = json.loads((directory / f"{backend}.json").read_text())
                report["backends"][backend] = metadata
                _write_report(output, report)
            hashes = {row["input_sha256"] for row in report["backends"].values()}
            shapes = {tuple(row["padded_shape"]) for row in report["backends"].values()}
            if len(hashes) != 1 or len(shapes) != 1:
                raise AssertionError("Backends did not receive identical input and FFT shapes")
            report["padded_shape"] = list(next(iter(shapes)))
            comparisons = [
                ("rust_gpu", "rust_cpu", True),
                ("rust_gpu", "python_gpu", True),
                ("python_gpu", "rust_cpu", False),
            ]
            if include_python_optimized:
                comparisons.extend([
                    ("python_gpu_optimized", "python_gpu", True),
                    ("python_gpu_optimized", "rust_gpu", True),
                    ("python_gpu_optimized", "rust_cpu", True),
                ])
            for actual_backend, reference_backend, required in comparisons:
                for index, depth in enumerate(depths):
                    row = {
                        "actual_backend": actual_backend,
                        "reference_backend": reference_backend,
                        "required": required,
                        "depth_m": depth,
                        **_metrics(
                            directory / f"{actual_backend}_{index}.npy",
                            directory / f"{reference_backend}_{index}.npy",
                        ),
                    }
                    row["passed"] = bool(
                        row["finite"]
                        and row["normalized_rmse"] <= normalized_rmse_limit
                        and row["max_absolute_error"] <= max_absolute_error_limit
                    )
                    report["comparisons"].append(row)
                    _write_report(output, report)
                    print(row, flush=True)
        report["passed"] = all(row["passed"] for row in report["comparisons"] if row["required"])
        report["status"] = "complete"
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        _write_report(output, report)
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        _write_report(output, report)
        raise
    if not report["passed"]:
        raise AssertionError(f"GPU numerical validation failed; see {output}")
    return report


if __name__ == "__main__":
    config = BenchmarkConfig()
    depths = (0.005, 0.010, 0.015)
    output = Path(__file__).resolve().parent / "results" / "gpu_numerical_validation.json"
    include_python_optimized = False
    python_options = None  # e.g. {"fft_strategy": "pruned", "first_axis": "y", "contiguous_fft": True}
    validate(
        config, depths, output,
        include_python_optimized=include_python_optimized,
        python_options=python_options,
    )
