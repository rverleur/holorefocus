"""Compare forward preparation and complete construction in isolated processes.

Edit the IDE configuration below. The frozen baseline is preparation-only;
neither constructor includes an initial refocus. Numerical validation is a
separate run in validate_preparation.py.
"""

import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .benchmark_python import (
        ROOT,
        BenchmarkConfig,
        _config,
        _fft_options,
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
        _fft_options,
        _git_metadata,
        _select_device,
        _summarize,
        _synchronizer,
        _write,
    )


def _backend(backend):
    if backend == "reference_bdf2":
        directory = ROOT / "benchmarks/padding_reference"
        manifest = json.loads((directory / "manifest.json").read_text())
        for name, digest in manifest["sha256"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise AssertionError(f"Preparation reference changed: {name}")
        package_name = "_holorefocus_preparation_reference"
        if package_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                package_name,
                directory / "__init__.py",
                submodule_search_locations=[str(directory)],
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[package_name] = module
            spec.loader.exec_module(module)
        package = sys.modules[package_name]
    elif backend == "current":
        package_name = "holorefocus"
        package = importlib.import_module(package_name)
    else:
        raise ValueError("backend must be 'reference_bdf2' or 'current'")
    return package.Hologram, importlib.import_module(f"{package_name}.preprocessing")


def _metadata(backend, config):
    cls, _ = _backend(backend)
    directory = Path(inspect.getfile(cls)).resolve().parent
    versions = {}
    for name in ("numpy", "torch", "holorefocus"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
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
            (ROOT / "benchmarks/padding_reference/manifest.json").read_text()
        ),
        "harness_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT / "benchmarks").glob("*.py"))
        },
        "input_dtype": "float32",
        "complex_dtype": "complex64",
    }


def _inputs(config):
    torch.set_num_threads(config.threads)
    if torch.get_num_interop_threads() != config.interop_threads:
        torch.set_num_interop_threads(config.interop_threads)
    device = _select_device(config.device)
    array = np.random.default_rng(config.seed).random(
        (config.height, config.width), dtype=np.float32
    )
    image = torch.from_numpy(array)
    return (
        image,
        device,
        _synchronizer(device),
        {
            "input_sha256": hashlib.sha256(memoryview(array)).hexdigest(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else ("Apple GPU via MPS" if device.type == "mps" else None),
            "actual_threads": {
                "intraop": torch.get_num_threads(),
                "interop": torch.get_num_interop_threads(),
            },
        },
    )


def _constructor_options(config, device, backend):
    return dict(
        wavelength=config.wavelength,
        pixel_pitch=config.pixel_pitch,
        padding_factor=config.padding_factor,
        **_fft_options(config, backend),
        apodization=config.apodization,
        padding_mode=config.padding_mode,
        padding_value=config.padding_value,
        device=device,
    )


def _padding_options(config, backend):
    return dict(
        mode=config.padding_mode,
        constant_value=config.padding_value,
        **_fft_options(config, backend),
    )


def _pad_fft(preprocessing, backend, windowed, config):
    if backend == "current":
        return preprocessing.prepare_spectrum(
            windowed, config.padding_factor, **_padding_options(config, backend)
        )
    padded, crop = preprocessing.pad_hologram(
        windowed, config.padding_factor, **_padding_options(config, backend)
    )
    return torch.fft.fft2(padded), crop


def _crop_metadata(crop):
    return {key: int(getattr(crop, key)) for key in ("top", "bottom", "left", "right")}


def benchmark(backend, stage, output_path, config=None):
    """Measure reference_bdf2/current and pad_fft/constructor in this process.

    pad_fft starts with a normalized, apodized tensor already on the device.
    constructor starts with the same host float32 tensor and includes transfer,
    normalization, apodization, forward preparation, and propagation kernel.
    """
    config = _config(config)
    if stage not in {"pad_fft", "constructor"}:
        raise ValueError("stage must be 'pad_fft' or 'constructor'")
    report = _metadata(backend, config)
    report.update(
        stage=stage,
        status="preparing",
        started_utc=datetime.now(timezone.utc).isoformat(),
        warmups=[],
        measurements=[],
    )
    report["timing_scope"] = (
        "all padding and forward FFT from an already normalized/apodized device tensor; synchronized complex64 spectrum"
        if stage == "pad_fft"
        else "complete public constructor from a host float32 tensor through transfer, normalization, apodization, padding/forward FFT and unit-kernel preparation; synchronized; no initial refocus"
    )
    report["construction_scope"] = (
        "preparation only; neither backend renders an initial refocus"
    )
    report["allocator_policy"] = (
        "normal allocator caches retained; previous result/engine released outside timing before the next call; no empty_cache calls"
    )
    _write(output_path, report)
    try:
        image, device, synchronize, metadata = _inputs(config)
        report.update(metadata)
        cls, preprocessing = _backend(backend)
        options = _constructor_options(config, device, backend)
        if stage == "pad_fft":
            # This setup is identical work but excluded from the stage timing.
            windowed = preprocessing.apply_apodization(
                preprocessing.normalize_hologram(image.to(device)),
                config.apodization,
            )
            synchronize()
            report["stage_input_sha256"] = hashlib.sha256(
                memoryview(
                    np.ascontiguousarray(windowed.detach().cpu().numpy()),
                )
            ).hexdigest()
        for phase, count in (
            ("warmups", config.warmup_trials),
            ("measurements", config.trials),
        ):
            report["status"] = phase
            for trial in range(count):
                synchronize()
                started = time.perf_counter_ns()
                result = (
                    _pad_fft(preprocessing, backend, windowed, config)
                    if stage == "pad_fft"
                    else cls(image=image, **options)
                )
                synchronize()
                seconds = (time.perf_counter_ns() - started) / 1e9
                prepared = (
                    result.core
                    if stage == "constructor" and backend == "current"
                    else result
                )
                spectrum, crop = (
                    result
                    if stage == "pad_fft"
                    else (prepared.spectrum, prepared.crop_region)
                )
                if spectrum.dtype != torch.complex64 or spectrum.ndim != 2:
                    raise AssertionError(
                        "Preparation must produce a 2D complex64 spectrum"
                    )
                details = {
                    "original_shape": [config.height, config.width],
                    "padded_shape": list(spectrum.shape),
                    "actual_device": str(spectrum.device),
                    "actual_complex_dtype": str(spectrum.dtype),
                    "crop_region": _crop_metadata(crop),
                }
                if (
                    report.get("padded_shape", details["padded_shape"])
                    != details["padded_shape"]
                ):
                    raise AssertionError("Prepared shape changed between trials")
                report.update(details)
                report[phase].append({"trial": trial + 1, "seconds": seconds})
                # Do not retain the previous large tensor/engine during the
                # next allocation, and do not time destruction or bookkeeping.
                del spectrum, crop, result
                _write(output_path, report)
                print(
                    f"{backend}/{stage}: {phase} {trial + 1}/{count}: {seconds:.6f}s",
                    flush=True,
                )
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
    backends=("reference_bdf2", "current"),
    stages=("pad_fft", "constructor"),
):
    """Run all four cases sequentially with a fresh interpreter per case."""
    config = _config(config)
    directory = Path(
        output_directory or ROOT / "benchmarks/results/separable_padding"
    ).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    code = "import json,sys; from benchmarks.benchmark_preparation import benchmark; benchmark(**json.load(sys.stdin))"
    reports = []
    for backend in backends:
        for stage in stages:
            path = directory / f"{backend}_{stage}.json"
            payload = dict(
                backend=backend,
                stage=stage,
                output_path=str(path),
                config=asdict(config),
            )
            subprocess.run(
                [sys.executable, "-c", code],
                input=json.dumps(payload),
                text=True,
                cwd=ROOT,
                check=True,
            )
            reports.append(json.loads(path.read_text()))
    signatures = {
        (
            row["input_sha256"],
            tuple(row["padded_shape"]),
            row["actual_device"],
            tuple(row["crop_region"].values()),
        )
        for row in reports
    }
    if len(signatures) != 1:
        raise AssertionError(
            "Preparation cases used different input, shape, device or crop"
        )
    stage_hashes = {
        row["stage_input_sha256"] for row in reports if row["stage"] == "pad_fft"
    }
    if len(stage_hashes) > 1:
        raise AssertionError("Forward-stage inputs differ between implementations")
    return reports


if __name__ == "__main__":
    config = BenchmarkConfig()
    output_directory = ROOT / "benchmarks/results/separable_padding"
    run_benchmarks(config, output_directory)
