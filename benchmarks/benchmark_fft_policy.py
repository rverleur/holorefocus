"""Public FFT-policy workflow benchmark; configure the IDE entry point below.

Constructor+refocus and new_frame+refocus are timed directly. Each policy/case
runs in a fresh process; setup, first-call compilation, steady scopes and
numerical checks stay separate. Existing compiler disk caches remain enabled.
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
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from holorefocus import Hologram
from holorefocus.propagation_product import compilation_diagnostics, effective_method

if __package__:
    from .benchmark_python import (
        ROOT,
        _git_metadata,
        _select_device,
        _summarize,
        _synchronizer,
        _write,
    )
else:
    from benchmark_python import (
        ROOT,
        _git_metadata,
        _select_device,
        _summarize,
        _synchronizer,
        _write,
    )


@dataclass(frozen=True)
class PolicyCase:
    name: str
    height: int
    width: int
    padding_factor: float


@dataclass(frozen=True)
class PolicyConfig:
    device: str = "mps"
    seed: int = 20261208
    threads: int = 12
    interop_threads: int = 1
    warmup_trials: int = 3
    trials: int = 30
    bootstrap_samples: int = 10000
    wavelength: float = 532e-9
    pixel_pitch: float = 1.07e-6
    depth_min: float = 0.005
    depth_max: float = 0.015
    depth_count: int = 10
    apodization: str | None = "hann"
    padding_mode: str = "replicate"
    padding_value: float = 0.0
    include_host: bool = True
    hardware: str = "Apple M4 Max; 128 GiB RAM"


SMALL_CASES = (
    PolicyCase("smooth", 320, 480, 0.25),
    PolicyCase("rough", 509, 769, 0.0),
    PolicyCase("above_power", 1025, 2049, 0.0),
)
LARGE_CASES = (
    PolicyCase("default_5000x4000", 5000, 4000, 1.0),
    PolicyCase("unpadded_5000x4000", 5000, 4000, 0.0),
)


def _arguments(case, config):
    case = PolicyCase(**case) if isinstance(case, dict) else case
    config = (
        PolicyConfig(**config) if isinstance(config, dict) else config or PolicyConfig()
    )
    if (
        min(
            case.height,
            case.width,
            config.trials,
            config.threads,
            config.interop_threads,
            config.depth_count,
        )
        < 1
        or config.warmup_trials < 0
    ):
        raise ValueError(
            "Dimensions/counts must be positive and warmup_trials nonnegative"
        )
    return case, config


def _sources():
    paths = [
        *sorted((ROOT / "src/holorefocus").glob("*.py")),
        Path(__file__),
        ROOT / "benchmarks/benchmark_python.py",
    ]
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def _digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def _environment(case, config):
    torch.set_num_threads(config.threads)
    if torch.get_num_interop_threads() != config.interop_threads:
        torch.set_num_interop_threads(config.interop_threads)
    device = _select_device(config.device)
    image = np.random.default_rng(config.seed).random(
        (case.height, case.width), dtype=np.float32
    )
    metadata = {
        "case": asdict(case),
        "config": asdict(config),
        "git": _git_metadata(),
        "source_sha256": _sources(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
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
                "TRITON_CACHE_DIR",
            )
        },
        "compiler_cache_note": "Existing disk caches were not cleared; first-in-process is not scratch-compilation latency.",
    }
    return image, device, _synchronizer(device), metadata


def _construct(image, case, policy, config, device):
    return Hologram(
        image,
        wavelength=config.wavelength,
        pixel_pitch=config.pixel_pitch,
        padding_factor=case.padding_factor,
        fft_size=policy,
        apodization=config.apodization,
        padding_mode=config.padding_mode,
        padding_value=config.padding_value,
        fusion="auto",
        device=device,
    )


@contextmanager
def _calibration_selector(case, candidate, policy):
    """Override only this isolated worker's internal selector for calibration.

    This is never a public runtime shape override. Every report records the
    forced candidate; ordinary benchmark calls leave the selector untouched.
    """
    if candidate is None:
        yield None
        return
    if policy != "auto" or candidate not in ("round_x", "round_y"):
        raise ValueError(
            "Calibration candidates are round_x/round_y with fft_size='auto'"
        )
    original = (case.height, case.width)
    geometric = tuple(n + 2 * int(case.padding_factor * n) for n in original)
    rounded = tuple(1 << (n - 1).bit_length() for n in geometric)
    forced = (
        (geometric[0], rounded[1])
        if candidate == "round_x"
        else (rounded[0], geometric[1])
    )

    def choose(original_shape, geometric_shape, *, policy="auto", device_type="cpu"):
        if (
            tuple(original_shape) != original
            or tuple(geometric_shape) != geometric
            or policy != "auto"
        ):
            raise AssertionError(
                "Unexpected input to the isolated calibration selector"
            )
        return forced

    details = {
        "candidate": candidate,
        "geometric_shape": geometric,
        "forced_shape": forced,
        "scope": "Calibration only: this worker patches the internal selector; the public auto decision is bypassed. No public shape-override API is added.",
    }
    with patch("holorefocus.preprocessing.choose_fft_shape", side_effect=choose):
        yield details


def _tensor_info(value):
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "strides_elements": list(value.stride()),
        "contiguous": value.is_contiguous(),
    }


def _engine_info(engine, case, policy, device):
    core = engine.core
    geometric = tuple(
        n + 2 * int(case.padding_factor * n) for n in (case.height, case.width)
    )
    rounded = tuple(1 << (n - 1).bit_length() for n in geometric)
    if tuple(engine.original_shape) != (case.height, case.width):
        raise AssertionError("Unexpected original image shape")
    if any(
        actual not in (exact, power2)
        for actual, exact, power2 in zip(engine.padded_shape, geometric, rounded)
    ):
        raise AssertionError(
            "FFT policy selected a shape outside the exact/power2 axis candidates"
        )
    if policy == "exact" and tuple(engine.padded_shape) != geometric:
        raise AssertionError("Exact policy changed the geometric domain")
    if policy == "power2" and tuple(engine.padded_shape) != rounded:
        raise AssertionError("Power2 policy did not round both axes")
    if (
        core.spectrum.device.type != device.type
        or core.spectrum.dtype != torch.complex64
    ):
        raise AssertionError("Unexpected spectrum backend or dtype")
    crop = core.crop_region
    if (crop.top, crop.left) != (
        int(case.padding_factor * case.height),
        int(case.padding_factor * case.width),
    ):
        raise AssertionError("FFT rounding changed the geometric top/left crop")
    probe = torch.tensor([1.0], device=device, dtype=torch.float32)
    method = effective_method(
        core.spectrum, core.unit_kernel, probe, "auto", pure_phase=core._pure_phase
    )
    return {
        "fft_size": policy,
        "original_shape": list(engine.original_shape),
        "geometric_shape": geometric,
        "padded_shape": list(engine.padded_shape),
        "crop_region": asdict(crop),
        "spectrum": _tensor_info(core.spectrum),
        "unit_kernel": _tensor_info(core.unit_kernel),
        "effective_fusion": method,
        "pure_phase": bool(core._pure_phase),
    }


def _diagnostics(expected_method, expected_layouts=None):
    result = compilation_diagnostics()
    if (
        result["failures"]
        or result["auto_disabled_devices"]
        or result["capacity_failure"]
    ):
        raise AssertionError(f"Automatic compilation failed: {result}")
    if expected_method == "compiled" and result["ready_layouts"] < 1:
        raise AssertionError("Expected compiled execution was not observed")
    if (
        expected_layouts is not None
        and (result["cached_layouts"], result["ready_layouts"]) != expected_layouts
    ):
        raise AssertionError(
            "Repeated same-layout frames unexpectedly added compiled layouts"
        )
    return result


def _output_info(output, case, device):
    if tuple(output.shape) != (case.height, case.width):
        raise AssertionError("Unexpected refocus output shape")
    if isinstance(output, np.ndarray):
        if output.dtype != np.float32:
            raise AssertionError("Expected float32 NumPy output")
        return {
            "shape": list(output.shape),
            "dtype": str(output.dtype),
            "strides_bytes": list(output.strides),
        }
    if output.dtype != torch.float32 or output.device.type != device.type:
        raise AssertionError("Expected float32 tensor on requested device")
    return _tensor_info(output)


def benchmark(case, fft_size, output_path, config=None, calibration_candidate=None):
    """Time one public policy/case in this process; run_panel isolates workers."""
    case, config = _arguments(case, config)
    with _calibration_selector(case, calibration_candidate, fft_size) as calibration:
        return _benchmark(case, fft_size, output_path, config, calibration)


def _benchmark(case, fft_size, output_path, config, calibration):
    image, device, sync, report = _environment(case, config)
    image_tensor = torch.from_numpy(image)
    report.update(
        fft_size=fft_size,
        status="first_workflow",
        measurements={},
        calibration_only=calibration,
        started_utc=datetime.now(timezone.utc).isoformat(),
        initial_compilation_diagnostics=compilation_diagnostics(),
    )
    _write(output_path, report)

    # One contiguous first-in-process observation, with a constructor barrier
    # only to attribute setup versus lazy first-refocus startup separately.
    sync()
    started = time.perf_counter_ns()
    engine = _construct(image_tensor, case, fft_size, config, device)
    sync()
    constructed = time.perf_counter_ns()
    first_output = engine.refocus((config.depth_min + config.depth_max) / 2)
    sync()
    finished = time.perf_counter_ns()
    report["first_in_process"] = {
        "constructor_seconds": (constructed - started) / 1e9,
        "refocus_seconds": (finished - constructed) / 1e9,
        "constructor_and_refocus_seconds": (finished - started) / 1e9,
        "scope": "Direct constructor then first refocus; intermediate synchronization separates costs; no metadata work between them; disk compilation caches may exist.",
    }
    report["engine"] = _engine_info(engine, case, fft_size, device)
    report["resident_output"] = _output_info(first_output, case, device)
    del first_output
    report["post_first_compilation_diagnostics"] = _diagnostics(
        report["engine"]["effective_fusion"]
    )
    layout_counts = tuple(
        report["post_first_compilation_diagnostics"][key]
        for key in ("cached_layouts", "ready_layouts")
    )
    frame_image = np.random.default_rng(config.seed + 1).random(
        image.shape, dtype=np.float32
    )
    frame_tensor = torch.from_numpy(frame_image)
    report["new_frame_input_sha256"] = _digest(frame_image)
    depths = np.linspace(
        config.depth_min, config.depth_max, config.depth_count, dtype=np.float64
    ).tolist()
    report["requested_depth_cycle"] = depths
    report["scalar_phase_cycle_float32"] = np.asarray(
        [(z / config.wavelength) * math.tau for z in depths], dtype=np.float32
    ).tolist()
    report["timing_scopes"] = {
        "constructor_refocus": "Direct public constructor from host tensor plus resident refocus, one synchronization at end",
        "new_frame_refocus": "Direct public new_frame from host tensor plus resident refocus, one synchronization at end",
        "constructor": "Warm public constructor from host tensor through completed spectrum/coefficient preparation",
        "new_frame": "Warm public new_frame from host tensor through completed spectrum, reusing window/background/coefficient",
        "resident": "Prepared public refocus through completed device tensor",
        "host": "Prepared public refocus through completed NumPy output, including readback",
    }
    operations = [
        "constructor_refocus",
        "new_frame_refocus",
        "constructor",
        "new_frame",
        "resident",
    ]
    if config.include_host:
        operations.append("host")
    report["status"] = "timing"
    for operation in operations:
        result = {
            "warmups": [],
            "trials": [],
            "diagnostics_before": _diagnostics(
                report["engine"]["effective_fusion"], layout_counts
            ),
        }
        report["measurements"][operation] = result
        for index in range(config.warmup_trials + config.trials):
            depth = depths[max(index - config.warmup_trials, 0) % len(depths)]
            sync()
            started = time.perf_counter_ns()
            if operation.startswith("constructor"):
                new_engine = _construct(image_tensor, case, fft_size, config, device)
                output = (
                    new_engine.refocus(depth)
                    if operation == "constructor_refocus"
                    else None
                )
            elif operation.startswith("new_frame"):
                new_engine = engine.new_frame(frame_tensor)
                output = (
                    new_engine.refocus(depth)
                    if operation == "new_frame_refocus"
                    else None
                )
            else:
                output = engine.refocus(
                    depth, output="numpy" if operation == "host" else "tensor"
                )
            sync()
            elapsed = (time.perf_counter_ns() - started) / 1e9
            if index == 0 and output is not None:
                result["output"] = _output_info(output, case, device)
            if operation.startswith(("constructor", "new_frame")):
                if index == 0:
                    if (
                        new_engine.core.spectrum.data_ptr()
                        == engine.core.spectrum.data_ptr()
                    ):
                        raise AssertionError(
                            "A new object reused the original image spectrum"
                        )
                    if (
                        operation.startswith("new_frame")
                        and new_engine.core.unit_kernel.data_ptr()
                        != engine.core.unit_kernel.data_ptr()
                    ):
                        raise AssertionError(
                            "new_frame did not reuse the optical coefficient"
                        )
                del new_engine
            del output
            key = "warmups" if index < config.warmup_trials else "trials"
            result[key].append(
                {
                    "seconds": elapsed,
                    "depth": depth
                    if operation not in ("constructor", "new_frame")
                    else None,
                }
            )
            _write(output_path, report)
        result["summary"] = _summarize(
            [item["seconds"] for item in result["trials"]], config
        )
        result["diagnostics_after"] = _diagnostics(
            report["engine"]["effective_fusion"], layout_counts
        )
        _write(output_path, report)
        print(
            f"{config.device} {case.name} {fft_size} {operation}: {result['summary']['mean_seconds'] * 1000:.3f} ms",
            flush=True,
        )
    if (
        _digest(image) != report["input_sha256"]
        or _digest(frame_image) != report["new_frame_input_sha256"]
        or _sources() != report["source_sha256"]
    ):
        raise AssertionError("Source or input changed during timing")
    report.update(
        status="complete", completed_utc=datetime.now(timezone.utc).isoformat()
    )
    _write(output_path, report)
    return report


def _metrics(actual, reference, peak):
    if actual.shape != reference.shape:
        raise AssertionError("Array shapes differ")
    squared_error = squared_reference = maximum = 0.0
    changed = 0
    for start in range(0, actual.shape[0], 64):
        dtype = np.complex128 if np.iscomplexobj(actual) else np.float64
        a = np.asarray(actual[start : start + 64], dtype=dtype)
        b = np.asarray(reference[start : start + 64], dtype=dtype)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise AssertionError("Nonfinite validation output")
        difference = np.abs(a - b)
        maximum = max(maximum, float(difference.max()))
        squared_error += float(np.sum(difference * difference))
        squared_reference += float(np.sum(np.abs(b) ** 2))
        changed += int(np.count_nonzero(a != b))
    return {
        "all_finite": True,
        "bitwise_equal": changed == 0,
        "different_values": changed,
        "max_abs_error": maximum,
        "max_error_over_prepared_input_peak": maximum / max(peak, np.finfo(float).tiny),
        "normalized_rmse": float(
            np.sqrt(squared_error / max(squared_reference, np.finfo(float).tiny))
        ),
    }


def _independent_reference(image, shape, case, config, device):
    # Independent preparation uses full spatial padding and a single FFT2,
    # without calling any production preprocessing or propagation helper.
    prepared = torch.clamp(
        torch.from_numpy(image).to(device) / torch.ones((1, 1), device=device), min=0
    )
    if config.apodization == "hann":
        y = torch.hann_window(case.height, periodic=False, device=device)
        x = torch.hann_window(case.width, periodic=False, device=device)
        prepared = prepared * (y[:, None] * x[None, :])
    elif config.apodization is not None:
        raise ValueError("Validation supports Hann or no apodization")
    peak = float(prepared.abs().max().item())
    top, left = (
        int(case.padding_factor * case.height),
        int(case.padding_factor * case.width),
    )
    options = {"mode": config.padding_mode}
    if config.padding_mode == "constant":
        options["value"] = config.padding_value
    full = F.pad(prepared[None, None], (left, left, top, top), **options)
    extra_y, extra_x = shape[0] - full.shape[-2], shape[1] - full.shape[-1]
    full = F.pad(full, (0, extra_x, 0, extra_y), **options)[0, 0]
    spectrum = torch.fft.fft2(full)
    del full, prepared
    ratio = config.wavelength / config.pixel_pitch
    qy = ratio * torch.fft.fftfreq(shape[0], device=device, dtype=torch.float32)
    qx = ratio * torch.fft.fftfreq(shape[1], device=device, dtype=torch.float32)
    radius = qy[:, None].square() + qx[None, :].square()
    coefficient = 1j * radius / (1 + torch.sqrt((1 - radius).to(torch.complex64)))
    return spectrum, coefficient, peak, (top, left)


def validation_worker(
    case,
    fft_size,
    output_path,
    arrays_directory,
    config=None,
    calibration_candidate=None,
):
    """One independent same-grid worker; validation outputs go to temporary files."""
    case, config = _arguments(case, config)
    with _calibration_selector(case, calibration_candidate, fft_size) as calibration:
        return _validation_worker(
            case, fft_size, output_path, arrays_directory, config, calibration
        )


def _validation_worker(
    case, fft_size, output_path, arrays_directory, config, calibration
):
    image, device, sync, report = _environment(case, config)
    engine = _construct(torch.from_numpy(image), case, fft_size, config, device)
    report.update(
        fft_size=fft_size,
        calibration_only=calibration,
        status="validating",
        engine=_engine_info(engine, case, fft_size, device),
        scalar_results=[],
    )
    _write(output_path, report)
    spectrum, coefficient, peak, (top, left) = _independent_reference(
        image, tuple(engine.padded_shape), case, config, device
    )
    report["prepared_input_peak"] = peak
    report["reference_scope"] = (
        "Independent float32 full spatial padding/FFT2/IFFT2 with the same rationalized dimensionless coefficient and rounded phase; not a float64 physics or padding-error bound."
    )
    report["spectrum"] = _metrics(
        engine.core.spectrum.detach().cpu().numpy(),
        spectrum.detach().cpu().numpy(),
        peak,
    )
    passed = report["spectrum"]["normalized_rmse"] <= 1e-5
    arrays_directory = Path(arrays_directory)
    arrays_directory.mkdir(parents=True, exist_ok=True)
    label = f"calibration_{calibration['candidate']}" if calibration else fft_size
    for index, depth in enumerate(
        (config.depth_min, (config.depth_min + config.depth_max) / 2, config.depth_max)
    ):
        phase = torch.tensor(
            (depth / config.wavelength) * math.tau, dtype=torch.float32, device=device
        )
        reference = torch.fft.ifft2(spectrum * torch.exp(coefficient * phase)).abs()
        reference = (
            reference[top : top + case.height, left : left + case.width]
            .detach()
            .cpu()
            .numpy()
        )
        actual = engine.refocus(depth, output="numpy")
        metric = _metrics(actual, reference, peak)
        passed = (
            passed
            and metric["normalized_rmse"] <= 1e-5
            and metric["max_error_over_prepared_input_peak"] <= 1e-4
        )
        report["scalar_results"].append(
            {"depth": depth, "phase_float32": float(phase.item()), **metric}
        )
        np.save(arrays_directory / f"{label}_{index}.npy", actual)
        del reference, actual
        _write(output_path, report)
    report["compilation_diagnostics"] = _diagnostics(
        report["engine"]["effective_fusion"]
    )
    if (
        _sources() != report["source_sha256"]
        or _digest(image) != report["input_sha256"]
    ):
        raise AssertionError("Source or input changed during validation")
    report.update(
        status="complete" if passed else "failed",
        same_grid_thresholds_passed=bool(passed),
    )
    _write(output_path, report)
    if not passed:
        raise AssertionError(
            "Independent same-grid validation exceeded amplitude/spectrum thresholds"
        )
    return report


def _worker(function, arguments):
    source = (
        "import json; from benchmarks.benchmark_fft_policy import "
        + function
        + "; "
        + function
        + "(**json.loads("
        + repr(json.dumps(arguments))
        + "))"
    )
    subprocess.run([sys.executable, "-c", source], cwd=ROOT, check=True)


def _jobs(policies, calibration_candidates):
    return [(policy, policy, None) for policy in policies] + [
        (f"calibration_{candidate}", "auto", candidate)
        for candidate in calibration_candidates
    ]


def validate_case(
    case,
    output_path,
    config=None,
    policies=("auto", "exact", "power2"),
    calibration_candidates=(),
):
    """Fresh same-grid workers, followed by separate unthresholded cross-grid metrics."""
    case, config = _arguments(case, config)
    report = {
        "case": asdict(case),
        "config": asdict(config),
        "status": "validating",
        "workers": {},
        "cross_grid": [],
    }
    with tempfile.TemporaryDirectory(prefix="holorefocus-fft-policy-") as temporary:
        directory = Path(temporary)
        jobs = _jobs(policies, calibration_candidates)
        for label, policy, candidate in jobs:
            path = directory / f"{label}.json"
            _worker(
                "validation_worker",
                {
                    "case": asdict(case),
                    "fft_size": policy,
                    "output_path": str(path),
                    "arrays_directory": str(directory),
                    "config": asdict(config),
                    "calibration_candidate": candidate,
                },
            )
            report["workers"][label] = json.loads(path.read_text())
            _write(output_path, report)
        labels = [label for label, _, _ in jobs]
        for i, policy in enumerate(labels):
            for reference_policy in labels[i + 1 :]:
                for index in range(3):
                    actual = np.load(directory / f"{policy}_{index}.npy", mmap_mode="r")
                    reference = np.load(
                        directory / f"{reference_policy}_{index}.npy", mmap_mode="r"
                    )
                    worker = report["workers"][policy]
                    report["cross_grid"].append(
                        {
                            "actual_policy": policy,
                            "reference_policy": reference_policy,
                            "depth": worker["scalar_results"][index]["depth"],
                            "same_fft_shape": worker["engine"]["padded_shape"]
                            == report["workers"][reference_policy]["engine"][
                                "padded_shape"
                            ],
                            **_metrics(
                                actual, reference, worker["prepared_input_peak"]
                            ),
                        }
                    )
                    del actual, reference
    if (
        len({d["input_sha256"] for d in report["workers"].values()}) != 1
        or len(
            {
                json.dumps(d["source_sha256"], sort_keys=True)
                for d in report["workers"].values()
            }
        )
        != 1
    ):
        raise AssertionError("Validation workers used different inputs or sources")
    report.update(
        status="complete",
        cross_grid_note="Descriptive differences between sampled propagation domains; no cross-grid pass/fail threshold or physical-padding guarantee.",
    )
    _write(output_path, report)
    return report


def run_panel(
    cases=LARGE_CASES,
    devices=("mps",),
    policies=("auto", "exact", "power2"),
    output_directory=None,
    config=None,
    *,
    validate_first=True,
    calibration_candidates=(),
):
    """Run selected public API cases sequentially; each timing case is a new process."""
    config = config or PolicyConfig()
    directory = Path(output_directory or ROOT / "benchmarks/results/fft_policy")
    paths = []
    for device in devices:
        device_config = {**asdict(config), "device": device}
        for case in cases:
            if validate_first:
                validate_case(
                    case,
                    directory / f"{device}_{case.name}_validation.json",
                    device_config,
                    policies,
                    calibration_candidates,
                )
            for label, policy, candidate in _jobs(policies, calibration_candidates):
                path = directory / f"{device}_{case.name}_{label}.json"
                _worker(
                    "benchmark",
                    {
                        "case": asdict(case),
                        "fft_size": policy,
                        "output_path": str(path),
                        "config": device_config,
                        "calibration_candidate": candidate,
                    },
                )
                paths.append(path)
    return paths


if __name__ == "__main__":
    # Start with a compact pilot. Use trials=30 for full MPS workflow reports;
    # run CPU cases separately so they do not compete with GPU measurements.
    config = PolicyConfig(trials=7, warmup_trials=3, include_host=True)
    run_panel(
        cases=SMALL_CASES,
        devices=("cpu", "mps"),
        config=config,
        output_directory=ROOT / "benchmarks/results/fft_policy_small",
    )
