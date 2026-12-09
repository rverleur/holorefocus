"""Run real MATLAB adapters in isolated processes; configure below in an IDE."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from .benchmark_refocus import BenchmarkConfig, _git_metadata, _summarize
else:
    from benchmark_refocus import BenchmarkConfig, _git_metadata, _summarize


def _matlab_string(value):
    return "'" + str(value).replace("'", "''") + "'"


def _rows(value):
    """MATLAB JSON encodes a scalar struct as an object rather than a list."""
    return [value] if isinstance(value, dict) else value


def run_matlab(matlab, code, root):
    """Do not change the user's persistent Python or other MATLAB preferences."""
    with tempfile.TemporaryDirectory(prefix="holorefocus-matlab-prefs-") as preferences:
        return subprocess.run(
            [str(matlab), "-batch", code], cwd=root,
            env=dict(os.environ, MATLAB_PREFDIR=preferences), check=True,
        )


def _compare_binary(path, reference_path, shape):
    shape = tuple(shape)
    expected_bytes = int(np.prod(shape)) * np.dtype('<f4').itemsize
    if Path(path).stat().st_size != expected_bytes:
        raise AssertionError('MATLAB output file length does not match its float32 shape')
    actual = np.memmap(path, mode="r", dtype="<f4", shape=shape, order="F")
    reference = np.load(reference_path, mmap_mode="r", allow_pickle=False)
    if reference.shape != shape or reference.dtype != np.dtype(np.float32):
        raise AssertionError('Reference output must have the expected float32 shape')
    if Path(reference_path).stat().st_size != reference.offset + reference.nbytes:
        raise AssertionError('Reference output file length does not match its array header')
    squared_error = squared_reference = max_error = 0.0
    for start in range(0, shape[0], 128):
        block = np.asarray(actual[start:start + 128], dtype=np.float64)
        expected = np.asarray(reference[start:start + 128], dtype=np.float64)
        if not np.isfinite(block).all() or not np.isfinite(expected).all():
            return {"finite": False, "passed": False}
        difference = block - expected
        squared_error += float(np.sum(difference * difference))
        squared_reference += float(np.sum(expected * expected))
        max_error = max(max_error, float(np.max(np.abs(difference))))
    with np.errstate(over='ignore', invalid='ignore'):
        normalized_rmse = float(np.sqrt(squared_error / max(squared_reference, np.finfo(float).tiny)))
    return {
        "finite": True, "normalized_rmse": normalized_rmse if np.isfinite(normalized_rmse) else None,
        "max_absolute_error": max_error,
        "passed": normalized_rmse <= 1e-4 and max_error <= 1e-3,
    }


def _checked_shapes(metadata, original_shape, padded_shape=None):
    original = tuple(np.asarray(metadata['original_shape']).reshape(-1))
    padded = tuple(np.asarray(metadata['padded_shape']).reshape(-1))
    if original != tuple(original_shape):
        raise AssertionError('Engine original shape does not match the input image')
    if len(padded) != 2 or any(
        not np.isfinite(value) or value < size or value != int(value)
        for value, size in zip(padded, original_shape)
    ):
        raise AssertionError('Engine padded shape is invalid')
    if padded_shape is not None and padded != tuple(padded_shape):
        raise AssertionError('Engine padded shape differs from the Python reference')
    return [int(value) for value in padded]


def _checked_outputs(outputs, depths):
    outputs = _rows(outputs)
    if len(outputs) != len(depths):
        raise AssertionError('Validation output count differs from the requested depths')
    for output, depth in zip(outputs, depths):
        if not np.isclose(output['depth_m'], depth, rtol=1e-12, atol=1e-15):
            raise AssertionError('Validation output depth/order differs from the request')
    return outputs


def benchmark_matlab(
    matlab, config=None, *, cases=None, python_mode="InProcess",
    validation_depths=(0.005, 0.010, 0.015), output_directory=None,
):
    root = Path(__file__).resolve().parents[1]
    config = config or BenchmarkConfig()
    validation_depths = tuple(float(depth) for depth in validation_depths)
    if not all(np.isfinite(depth) for depth in validation_depths):
        raise ValueError('Validation depths must be finite')
    output_directory = Path(output_directory or root / "benchmarks/results").resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    cases = cases or tuple(
        (backend, output) for backend in ("matlab_python", "matlab_python_mex", "matlab_rust_mex")
        for output in ("resident", "host")
    )
    reports = []
    with tempfile.TemporaryDirectory(prefix="matlab-validation-", dir=output_directory) as temporary:
        temporary = Path(temporary)
        image = np.random.default_rng(config.seed).random((config.height, config.width), dtype=np.float32)
        input_hash = hashlib.sha256(memoryview(image)).hexdigest()
        input_path = temporary / "noise.bin"
        input_path.write_bytes(image.tobytes(order="F"))
        del image
        reference_metadata = None
        reference_outputs = []
        expected_padded_shape = None
        if validation_depths:
            payload = dict(
                backend="python_gpu", config=asdict(config), depths=list(validation_depths),
                directory=str(temporary),
            )
            subprocess.run(
                [sys.executable, "-c", "import json,sys; from benchmarks.validate_gpu import _export_backend; _export_backend(json.load(sys.stdin))"],
                input=json.dumps(payload), text=True, cwd=root, check=True,
            )
            reference_metadata = json.loads((temporary / 'python_gpu.json').read_text())
            if reference_metadata['input_sha256'] != input_hash:
                raise AssertionError('Python reference input differs from the seeded image')
            expected_padded_shape = _checked_shapes(
                reference_metadata, (config.height, config.width),
            )
            reference_outputs = _checked_outputs(reference_metadata['outputs'], validation_depths)
        for backend, output in cases:
            output_path = output_directory / f"{backend}_{output}.json"
            request_path = temporary / "request.json"
            request = dict(
                backend=backend, output_mode=output, config=asdict(config),
                depths_m=np.linspace(config.depth_min, config.depth_max, config.depth_count).tolist(),
                input_path=str(input_path), input_sha256=input_hash,
                output_path=str(output_path), python_executable=sys.executable,
                python_mode=python_mode, validation_depths_m=list(validation_depths),
                validation_directory=str(temporary),
                expected_padded_shape=expected_padded_shape,
            )
            request_path.write_text(json.dumps(request))
            print(f"Running MATLAB {backend}/{output}", flush=True)
            git = _git_metadata()
            try:
                run_matlab(matlab, f"addpath({_matlab_string(root / 'matlab')}); benchmark_matlab_case({_matlab_string(request_path)});", root)
            except subprocess.CalledProcessError as error:
                report = json.loads(output_path.read_text()) if output_path.exists() else request
                report.update(status="failed", error=f"MATLAB exited with code {error.returncode}", git=git)
                output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                raise
            report = json.loads(output_path.read_text())
            try:
                if report['status'] != 'complete':
                    raise AssertionError('MATLAB did not complete the requested benchmark')
                input_check = temporary / report.pop("input_check_filename")
                with input_check.open("rb") as stream:
                    report["input_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
                input_check.unlink()
                if report["input_sha256"] != input_hash:
                    raise AssertionError('MATLAB input bytes do not match the original seeded image')
                _checked_shapes(report, (config.height, config.width), expected_padded_shape)
                _checked_shapes(report['engine_info'], (config.height, config.width), report['padded_shape'])
                report["measurements"] = _rows(report["measurements"])
                report["warmups"] = _rows(report["warmups"])
                report.update(git=git, python_mode=python_mode if "python" in backend else None)
                report["source_sha256"] = {
                    str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted([
                        *root.joinpath("matlab").glob("*.m"), *root.joinpath("matlab").glob("*.c"),
                        *root.joinpath("matlab").glob("*.cpp"),
                        root / "benchmarks/benchmark_matlab.py", root / "benchmarks/matlab_bridge.py",
                        root / "benchmarks/python_optimized.py",
                        root / 'Cargo.toml', root / 'rust/include/holorefocus.h',
                        *root.joinpath("rust/src").rglob("*.rs"),
                        *root.joinpath("native/torch_backend").glob("*.cpp"),
                        *root.joinpath("native/torch_backend").glob("*.h"),
                    ])
                }
                report['compiled_artifact_sha256'] = {
                    str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted({
                        path for pattern in ('*.mex*', '*.dylib', '*.so', '*.dll')
                        for path in root.joinpath('matlab/build').glob(pattern)
                    })
                }
                if backend == "matlab_libtorch_mex":
                    manifest = root / "matlab/build/torch_runtime_manifest.json"
                    report["native_runtime_manifest"] = json.loads(manifest.read_text())
                    report["native_runtime_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
                report["summary"] = _summarize([row["seconds"] for row in report["measurements"]], config)
                report['validation_reference'] = reference_metadata
                report["validation"] = []
                outputs = _checked_outputs(report.pop('validation_outputs', []), validation_depths)
                for row, reference_output in zip(outputs, reference_outputs):
                    metrics = _compare_binary(
                        temporary / row["filename"], temporary / reference_output['filename'],
                        (config.height, config.width),
                    )
                    report["validation"].append({"depth_m": row["depth_m"], **metrics})
                    (temporary / row["filename"]).unlink()
                report['validation_status'] = 'checked' if validation_depths else 'not_requested'
                report["validation_passed"] = (
                    all(row["passed"] for row in report["validation"]) if validation_depths else None
                )
                if report["validation_passed"] is False:
                    raise AssertionError(f"MATLAB output validation failed: {output_path}")
            except Exception as error:
                report["status"] = "failed"
                report["error"] = str(error)
                report['validation_passed'] = False if validation_depths else None
                output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                raise
            output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            reports.append(report)
    return reports


if __name__ == "__main__":
    matlab = Path("/Applications/MATLAB_R2025b.app/bin/matlab")
    config = BenchmarkConfig()
    python_mode = "InProcess"
    benchmark_matlab(matlab, config, python_mode=python_mode)
