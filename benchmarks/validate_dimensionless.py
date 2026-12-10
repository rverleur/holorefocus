"""Compare dimensional and dimensionless float32 amplitudes to float64 physics.

Edit the IDE configuration below. Every backend runs in a fresh process, and
all pixels at every requested depth are compared. The CPU reference independently
takes one shared frozen-reference float32 prepared image, promotes it to
float64, then independently pads it, uses dimensional frequencies and the
original full-carrier complex128 transfer, and performs a complete 2-D inverse
FFT. It does not import the current core's padding, coefficients, or FFT pruning.
"""

import hashlib
import importlib.util
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .benchmark_python import (
        ROOT,
        _git_metadata,
        _select_device,
        _synchronizer,
        _write,
    )
else:
    from benchmark_python import (
        ROOT,
        _git_metadata,
        _select_device,
        _synchronizer,
        _write,
    )


@dataclass(frozen=True)
class ValidationConfig:
    height: int = 5000
    width: int = 4000
    seed: int = 20261208
    depths: tuple[float, ...] = (0.0, 0.005, 0.015)
    wavelength: float = 532e-9
    pixel_pitch: float = 1.07e-6
    padding_factor: float = 1.0
    use_next_power_of_two: bool = True
    apodization: str | None = "hann"
    padding_mode: str = "replicate"
    padding_value: float = 0.0
    background: str = "none"  # "none" or a deterministic nonuniform "ramp"
    device: str = "gpu"
    threads: int = 12
    interop_threads: int = 1
    row_block: int = 128
    maximum_peak_normalized_error: float | None = 1e-3


def _config(value=None):
    config = (
        ValidationConfig(**value)
        if isinstance(value, dict)
        else value or ValidationConfig()
    )
    for name in ("height", "width", "threads", "interop_threads", "row_block"):
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (
        isinstance(config.seed, bool)
        or not isinstance(config.seed, int)
        or config.seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer")
    depths = np.asarray(config.depths, dtype=np.float64)
    if depths.ndim != 1 or depths.size == 0 or not np.isfinite(depths).all():
        raise ValueError("depths must be a nonempty finite one-dimensional sequence")
    config = replace(config, depths=tuple(float(value) for value in depths))
    if not np.isfinite(
        [
            config.wavelength,
            config.pixel_pitch,
            config.padding_factor,
            config.padding_value,
        ]
    ).all():
        raise ValueError("Optical and padding values must be finite")
    if min(config.wavelength, config.pixel_pitch) <= 0 or config.padding_factor < 0:
        raise ValueError(
            "Optical values must be positive and padding_factor nonnegative"
        )
    if config.apodization not in (None, "hann") or config.padding_mode not in (
        "constant",
        "replicate",
        "reflect",
        "circular",
    ):
        raise ValueError("Unsupported apodization or padding mode")
    if config.background not in ("none", "ramp"):
        raise ValueError("background must be none or ramp")
    tolerance = config.maximum_peak_normalized_error
    if tolerance is not None and (not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("maximum_peak_normalized_error must be nonnegative and finite")
    return config


def _inputs(config):
    image = np.random.default_rng(config.seed).random(
        (config.height, config.width), dtype=np.float32
    )
    background = (
        None
        if config.background == "none"
        else np.linspace(
            0.75,
            1.5,
            image.size,
            dtype=np.float32,
        ).reshape(image.shape)
    )
    return image, background


def _hash_array(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def _source_metadata():
    reference = ROOT / "benchmarks/dimensional_reference"
    manifest = json.loads((reference / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        if hashlib.sha256((reference / name).read_bytes()).hexdigest() != expected:
            raise AssertionError(f"Frozen dimensional reference changed: {name}")
    return {
        "git": _git_metadata(),
        "frozen_reference": manifest,
        "current_source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT / "src/holorefocus").glob("*.py"))
        },
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": sys.version,
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }


def _legacy_class():
    folder = ROOT / "benchmarks/dimensional_reference"
    name = "_holorefocus_dimensional_reference"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, folder / "__init__.py", submodule_search_locations=[str(folder)]
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].Hologram


def _common_prepared_input(image, background, config):
    """Freeze identical float32 normalization/windowing for all three paths."""
    cls = _legacy_class()
    preprocessing = sys.modules[cls.__module__.rsplit(".", 1)[0] + ".preprocessing"]
    value = torch.from_numpy(image)
    frame = torch.from_numpy(background) if background is not None else None
    prepared = preprocessing.apply_apodization(
        preprocessing.normalize_hologram(value, frame), config.apodization
    )
    return prepared.contiguous().numpy()


class _Float64Reference:
    """Independent dimensional full-grid propagation of a shared prepared image."""

    def __init__(self, image, config):
        self.device = torch.device("cpu")
        self.original_shape = tuple(image.shape)
        prepared = torch.from_numpy(image).to(torch.float64)
        self.prepared_peak = float(prepared.abs().max())
        top, left = (
            int(config.padding_factor * config.height),
            int(config.padding_factor * config.width),
        )
        self.crop = (top, top + config.height, left, left + config.width)

        def pad(image, margins):
            options = {"mode": config.padding_mode}
            if config.padding_mode == "constant":
                options["value"] = config.padding_value
            return F.pad(image[None, None], margins, **options)[0, 0]

        padded = pad(prepared, (left, left, top, top))
        if config.use_next_power_of_two:
            h, w = padded.shape
            target_h, target_w = 1 << (h - 1).bit_length(), 1 << (w - 1).bit_length()
            padded = pad(padded, (0, target_w - w, 0, target_h - h))
        self.padded_shape = tuple(padded.shape)
        self.spectrum = torch.fft.fft2(padded)
        del padded, prepared
        h, w = self.padded_shape
        fy = torch.fft.fftfreq(h, d=config.pixel_pitch, dtype=torch.float64)
        fx = torch.fft.fftfreq(w, d=config.pixel_pitch, dtype=torch.float64)
        self.coefficient = torch.empty((h, w), dtype=torch.complex128)
        # Block coefficient preparation to avoid several additional full grids.
        for start in range(0, h, config.row_block):
            stop = min(start + config.row_block, h)
            radicand = (
                1.0
                - (config.wavelength * fx[None, :]).square()
                - (config.wavelength * fy[start:stop, None]).square()
            )
            self.coefficient[start:stop] = (
                -1j
                * (math.tau / config.wavelength)
                * torch.sqrt(radicand.to(torch.complex128))
            )

    def refocus(self, depth):
        transferred = (self.coefficient * float(depth)).exp_()
        transferred.mul_(self.spectrum)
        field = torch.fft.ifft2(transferred)
        top, bottom, left, right = self.crop
        return field[top:bottom, left:right].abs()


def _store(array, path, rows):
    if torch.is_tensor(array):
        array = array.detach().cpu().numpy()
    array = np.asarray(array)
    if (
        array.ndim != 2
        or array.dtype not in (np.float32, np.float64)
        or not np.isfinite(array).all()
    ):
        raise AssertionError("Expected finite 2D float32/float64 amplitudes")
    stored = np.lib.format.open_memmap(
        path, mode="w+", shape=array.shape, dtype=array.dtype
    )
    digest = hashlib.sha256()
    for start in range(0, array.shape[0], rows):
        block = np.ascontiguousarray(array[start : start + rows])
        stored[start : start + rows] = block
        digest.update(memoryview(block))
    stored.flush()
    del stored
    return {
        "filename": path.name,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": digest.hexdigest(),
    }


def _export(payload):
    config = _config(payload["config"])
    backend, directory = payload["backend"], Path(payload["directory"])
    report = {"backend": backend, "config": asdict(config), **_source_metadata()}
    torch.set_num_threads(config.threads)
    torch.set_num_interop_threads(config.interop_threads)
    image, background = _inputs(config)
    prepared_image = _common_prepared_input(image, background, config)
    report.update(
        input_sha256=_hash_array(image),
        raw_input_peak=float(np.abs(image).max()),
        prepared_input_sha256=_hash_array(prepared_image),
        prepared_input_peak=float(np.abs(prepared_image).max()),
        preparation_scope="frozen float32 CPU normalization/windowing shared exactly by all backends; float32 backends receive prepared image with background/window disabled",
        background_sha256=_hash_array(background) if background is not None else None,
        actual_threads={
            "intraop": torch.get_num_threads(),
            "interop": torch.get_num_interop_threads(),
        },
    )
    device = (
        torch.device("cpu")
        if backend == "physical_float64"
        else _select_device(config.device)
    )
    synchronize = _synchronizer(device)
    with torch.inference_mode():
        synchronize()
        started = time.perf_counter_ns()
        if backend == "physical_float64":
            engine = _Float64Reference(prepared_image, config)
            crop = engine.crop
        else:
            if backend == "legacy_float32":
                cls = _legacy_class()
            elif backend == "dimensionless_float32":
                from holorefocus import Hologram

                cls = Hologram
            else:
                raise ValueError("Unknown validation backend")
            engine = cls(
                prepared_image,
                wavelength=config.wavelength,
                pixel_pitch=config.pixel_pitch,
                background=None,
                padding_factor=config.padding_factor,
                **(
                    {"fft_size": "power2" if config.use_next_power_of_two else "exact"}
                    if backend == "dimensionless_float32"
                    else {"use_next_power_of_two": config.use_next_power_of_two}
                ),
                apodization=None,
                padding_mode=config.padding_mode,
                padding_value=config.padding_value,
                device=device,
            )
            prepared = engine.core if hasattr(engine, "core") else engine
            region = prepared.crop_region
            crop = (region.top, region.bottom, region.left, region.right)
        synchronize()
        report.update(
            constructor_seconds=(time.perf_counter_ns() - started) / 1e9,
            padded_shape=list(engine.padded_shape),
            original_shape=list(engine.original_shape),
            crop_region=list(crop),
            actual_device=str(engine.device),
            outputs=[],
        )
        if backend == "physical_float64":
            report.update(
                prepared_peak=engine.prepared_peak,
                complex_dtype="complex128",
                input_calculation_dtype="float64",
                reference_definition="identical frozen float32 prepared input promoted to float64; independent two-stage padding, dimensional frequencies, full carrier, full complex128 fft2/ifft2",
            )
        else:
            report.update(complex_dtype="complex64", input_calculation_dtype="float32")
        for index, depth in enumerate(config.depths):
            synchronize()
            started = time.perf_counter_ns()
            result = (
                engine.refocus(depth)
                if backend == "physical_float64"
                else engine.refocus(depth, output="numpy")
            )
            synchronize()
            seconds = (time.perf_counter_ns() - started) / 1e9
            if tuple(result.shape) != (config.height, config.width):
                raise AssertionError("Unexpected refocus shape")
            metadata = _store(
                result, directory / f"{backend}_{index}.npy", config.row_block
            )
            report["outputs"].append(
                {"depth": float(depth), "refocus_seconds": seconds, **metadata}
            )
            del result
        _write(directory / f"{backend}.json", report)


def _load_verified(directory, metadata, expected_shape, expected_dtype):
    array = np.load(directory / metadata["filename"], mmap_mode="r", allow_pickle=False)
    if (directory / metadata["filename"]).stat().st_size != array.offset + array.nbytes:
        raise AssertionError("Validation output file length changed")
    if array.shape != tuple(expected_shape) or array.dtype != expected_dtype:
        raise AssertionError("Validation output shape/dtype changed")
    if metadata["shape"] != list(array.shape) or metadata["dtype"] != str(array.dtype):
        raise AssertionError("Validation output metadata mismatch")
    digest = hashlib.sha256()
    for start in range(0, array.shape[0], 128):
        block = np.ascontiguousarray(array[start : start + 128])
        if not np.isfinite(block).all():
            raise AssertionError("Nonfinite validation pixels")
        digest.update(memoryview(block))
    if digest.hexdigest() != metadata["sha256"]:
        raise AssertionError("Validation output hash mismatch")
    return array


def _metrics(actual, expected, prepared_peak, rows):
    maximum = square_error = square_reference = reference_peak = 0.0
    location = (0, 0)
    actual_at_max = reference_at_max = 0.0
    for start in range(0, actual.shape[0], rows):
        received = np.asarray(actual[start : start + rows], dtype=np.float64)
        reference = np.asarray(expected[start : start + rows], dtype=np.float64)
        difference = received - reference
        absolute = np.abs(difference)
        flat = int(absolute.argmax())
        candidate = float(absolute.flat[flat])
        if candidate >= maximum:
            row, column = np.unravel_index(flat, absolute.shape)
            maximum, location = candidate, (start + int(row), int(column))
            actual_at_max, reference_at_max = (
                float(received[row, column]),
                float(reference[row, column]),
            )
        square_error += float(np.square(difference).sum())
        square_reference += float(np.square(reference).sum())
        reference_peak = max(reference_peak, float(np.abs(reference).max()))
    if prepared_peak == 0 and maximum != 0:
        raise AssertionError(
            "Zero prepared input requires an exactly zero amplitude error"
        )
    return {
        "pixels_compared": int(actual.size),
        "max_abs_error": maximum,
        "max_error_pixel": list(location),
        "actual_at_max_error": actual_at_max,
        "reference_at_max_error": reference_at_max,
        "prepared_input_peak": prepared_peak,
        "max_error_over_prepared_input_peak": maximum / prepared_peak
        if prepared_peak
        else maximum,
        "reference_peak": reference_peak,
        "rms_error": math.sqrt(square_error / actual.size),
        "normalized_rms_error": math.sqrt(square_error / square_reference)
        if square_reference
        else math.sqrt(square_error),
    }


def validate(config=None, output_path=None):
    config = _config(config)
    path = Path(
        output_path or ROOT / "benchmarks/results/dimensionless/validation.json"
    ).resolve()
    report = {
        "config": asdict(config),
        **_source_metadata(),
        "status": "exporting",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "acceptance_definition": "maximum absolute amplitude error across every pixel divided by peak absolute common prepared input (after float32 normalization/windowing)",
        "timing_note": "single validation preparation/refocus calls; no warmups or repeated performance benchmark",
        "backends": [],
        "comparisons": [],
    }
    _write(path, report)
    backends = ("physical_float64", "legacy_float32", "dimensionless_float32")
    code = "import json,sys; from benchmarks.validate_dimensionless import _export; _export(json.load(sys.stdin))"
    try:
        with tempfile.TemporaryDirectory(
            prefix="holorefocus-dimensionless-"
        ) as temporary:
            directory = Path(temporary)
            for backend in backends:
                payload = dict(
                    config=asdict(config), backend=backend, directory=str(directory)
                )
                subprocess.run(
                    [sys.executable, "-c", code],
                    cwd=ROOT,
                    input=json.dumps(payload),
                    text=True,
                    check=True,
                )
                report["backends"].append(
                    json.loads((directory / f"{backend}.json").read_text())
                )
                _write(path, report)
            signatures = {
                (
                    row["input_sha256"],
                    row["background_sha256"],
                    row["prepared_input_sha256"],
                    row["prepared_input_peak"],
                    tuple(row["padded_shape"]),
                    tuple(row["crop_region"]),
                )
                for row in report["backends"]
            }
            if len(signatures) != 1:
                raise AssertionError(
                    "Backends used different raw/prepared input, background, padded shape or crop"
                )
            for row in report["backends"]:
                if (
                    row["current_source_sha256"] != report["current_source_sha256"]
                    or row["harness_sha256"] != report["harness_sha256"]
                ):
                    raise AssertionError("Validation source changed during execution")
                if len(row["outputs"]) != len(config.depths) or [
                    value["depth"] for value in row["outputs"]
                ] != list(config.depths):
                    raise AssertionError(
                        "Backends returned different depth counts/order"
                    )
            reference = report["backends"][0]
            for backend in report["backends"][1:]:
                for index, depth in enumerate(config.depths):
                    expected = _load_verified(
                        directory,
                        reference["outputs"][index],
                        (config.height, config.width),
                        np.float64,
                    )
                    actual = _load_verified(
                        directory,
                        backend["outputs"][index],
                        (config.height, config.width),
                        np.float32,
                    )
                    metrics = _metrics(
                        actual,
                        expected,
                        reference["prepared_input_peak"],
                        config.row_block,
                    )
                    tolerance = config.maximum_peak_normalized_error
                    report["comparisons"].append(
                        {
                            "backend": backend["backend"],
                            "depth": float(depth),
                            **metrics,
                            "within_tolerance": None
                            if tolerance is None
                            else metrics["max_error_over_prepared_input_peak"]
                            <= tolerance,
                        }
                    )
                    del actual, expected
            current = [
                row
                for row in report["comparisons"]
                if row["backend"] == "dimensionless_float32"
            ]
            report["maximum_current_error_over_prepared_input_peak"] = max(
                row["max_error_over_prepared_input_peak"] for row in current
            )
            report["current_within_tolerance"] = (
                None
                if config.maximum_peak_normalized_error is None
                else all(row["within_tolerance"] for row in current)
            )
            report.update(
                status="complete", completed_utc=datetime.now(timezone.utc).isoformat()
            )
            _write(path, report)
        return report
    except BaseException as error:
        report.update(
            status="failed", error=str(error), traceback=traceback.format_exc()
        )
        _write(path, report)
        raise


if __name__ == "__main__":
    config = ValidationConfig()
    output_path = ROOT / "benchmarks/results/dimensionless/validation.json"
    validate(config, output_path)
