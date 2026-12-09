"""Correctness of the optional, explicitly selected native GPU backend."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from holorefocus import Hologram


def _image(shape=(7, 9)):
    return np.random.default_rng(629).random(shape, dtype=np.float32)


def _hologram(image, device, **options):
    return Hologram(
        image=image,
        **{
            "wavelength": 532e-9,
            "pixel_pitch": 1.07e-6,
            "padding_factor": 0.25,
            "device": device,
            "threads": 2,
            **options,
        },
    )


@pytest.fixture(scope="session")
def gpu_available():
    try:
        probe = _hologram(_image((4, 4)), "gpu", padding_factor=0.0)
        probe.refocus_gpu(0.0).synchronize()
    except RuntimeError as error:
        if os.environ.get("HOLOREFOCUS_TEST_GPU") == "1":
            pytest.fail(f"A native GPU is required for this test run: {error}")
        pytest.skip(f"Native GPU unavailable: {error}")
    return probe.gpu_info


def _assert_close(actual, expected, *, normalized_rmse_limit=1e-5):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float32
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-5)
    difference = actual.astype(np.float64) - expected
    rmse = np.sqrt(np.mean(difference * difference))
    reference_rms = np.sqrt(np.mean(expected.astype(np.float64) ** 2))
    normalized_rmse = float(rmse / max(reference_rms, np.finfo(np.float32).tiny))
    assert normalized_rmse <= normalized_rmse_limit, normalized_rmse


@pytest.mark.parametrize("shape", [(8, 8), (8, 16), (5, 7)])
def test_gpu_resident_refocus_matches_cpu_at_large_and_negative_phases(gpu_available, shape):
    image = _image(shape)
    gpu = _hologram(image, "gpu")
    cpu = _hologram(image, "cpu")
    assert gpu.original_shape == cpu.original_shape == shape
    assert gpu.padded_shape == cpu.padded_shape
    for depth in (0.0, 0.005, 0.010, 0.015, -0.005):
        resident = gpu.refocus_gpu(depth)
        assert tuple(resident.shape) == shape
        assert resident.dtype == "float32"
        resident.synchronize()
        _assert_close(resident.to_numpy(), cpu.refocus(depth))


@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (8, 1)])
def test_gpu_singleton_fft_axes_when_supported(gpu_available, shape):
    image = _image(shape)
    try:
        gpu = _hologram(image, "gpu", padding_factor=0.0)
    except (ValueError, RuntimeError) as error:
        pytest.skip(f"This GPU implementation does not support singleton FFT axes: {error}")
    cpu = _hologram(image, "cpu", padding_factor=0.0)
    _assert_close(gpu.refocus([0.0, 0.005, 0.015]), cpu.refocus([0.0, 0.005, 0.015]))


@pytest.mark.parametrize("mode", ["constant", "replicate", "reflect", "circular"])
def test_gpu_readback_and_padding_modes_match_cpu(gpu_available, mode):
    image = _image((7, 9))
    options = dict(padding_factor=0.2, padding_mode=mode, padding_value=0.3, apodization=None)
    gpu = _hologram(image, "gpu", **options)
    cpu = _hologram(image, "cpu", **options)
    for depth in (0.007, [0.0, 0.005, 0.015]):
        actual = gpu.refocus(depth)
        assert isinstance(actual, np.ndarray)
        _assert_close(actual, cpu.refocus(depth))


def test_gpu_zero_depth_has_correct_normalization_window_and_fft_scale(gpu_available):
    image = _image((7, 9))
    gpu = _hologram(image, "gpu", background=np.array([[2.0]], dtype=np.float32))
    expected = image / np.float32(2.0)
    expected *= np.outer(np.hanning(7), np.hanning(9)).astype(np.float32)
    _assert_close(gpu.refocus(0.0), expected)


def test_gpu_evanescent_frequencies_match_cpu(gpu_available):
    image = _image((8, 8))
    options = dict(pixel_pitch=100e-9, padding_factor=0.0, apodization=None)
    gpu = _hologram(image, "gpu", **options)
    cpu = _hologram(image, "cpu", **options)
    _assert_close(gpu.refocus([-2e-8, 0.0, 2e-8]), cpu.refocus([-2e-8, 0.0, 2e-8]))


def test_gpu_handles_and_readback_arrays_remain_independent(gpu_available):
    gpu = _hologram(_image(), "gpu")
    first = gpu.refocus_gpu(0.005)
    first.synchronize()
    expected = first.to_numpy().copy()
    second = gpu.refocus_gpu(0.015)
    second.synchronize()
    _assert_close(first.to_numpy(), expected)
    readback = first.to_numpy()
    readback.fill(-1)
    _assert_close(first.to_numpy(), expected)
    host_result = gpu.refocus(0.010)
    snapshot = host_result.copy()
    gpu.refocus(0.005)
    np.testing.assert_array_equal(host_result, snapshot)


def test_queued_depths_keep_their_own_parameters_and_outputs(gpu_available):
    image = _image((8, 16))
    gpu = _hologram(image, "gpu")
    cpu = _hologram(image, "cpu")
    depths = (0.005, 0.015, -0.010)
    outputs = [gpu.refocus_gpu(depth) for depth in depths]
    # Submit all depths before waiting: uniform writes must remain ordered.
    for output, depth in zip(outputs, depths):
        _assert_close(output.to_numpy(), cpu.refocus(depth))


def test_gpu_magnitude_does_not_overflow_before_fft_normalization(gpu_available):
    image = np.full((32, 32), 1e18, dtype=np.float32)
    gpu = _hologram(image, "gpu", padding_factor=0.0, apodization=None)
    output = gpu.refocus(0.0)
    assert np.isfinite(output).all()
    np.testing.assert_allclose(output, image, rtol=1e-5)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_gpu_projection_matches_cpu_and_keeps_first_depth_ties(gpu_available, batch_size):
    image = _image()
    gpu = _hologram(image, "gpu")
    cpu = _hologram(image, "cpu")
    actual = gpu.minimum_amplitude_projection(0.001, 0.05, steps=5, batch_size=batch_size)
    expected = cpu.minimum_amplitude_projection(0.001, 0.05, steps=5, batch_size=batch_size)
    _assert_close(actual[..., 0], expected[..., 0])
    np.testing.assert_array_equal(actual[..., 1], expected[..., 1])
    zero = _hologram(np.zeros((5, 7), dtype=np.float32), "gpu")
    tied = zero.minimum_amplitude_projection(0.001953125, 0.0078125, steps=4, batch_size=batch_size)
    np.testing.assert_array_equal(tied[..., 0], np.zeros((5, 7), dtype=np.float32))
    np.testing.assert_array_equal(tied[..., 1], np.full((5, 7), 0.001953125, dtype=np.float32))


def test_gpu_adapter_metadata_is_explicit_and_default_remains_cpu(gpu_available):
    assert isinstance(gpu_available, dict)
    assert gpu_available["adapter_name"]
    assert gpu_available["backend"]
    cpu = Hologram(image=_image(), wavelength=532e-9, pixel_pitch=1.07e-6, threads=2)
    assert str(cpu.device) == "cpu"


def test_gpu_rejects_non_power_of_two_fft_domain(gpu_available):
    with pytest.raises((ValueError, RuntimeError), match="[Pp]ower|[Rr]adix"):
        _hologram(_image((5, 7)), "gpu", padding_factor=0.0, use_next_power_of_two=False)


def _torch_gpu_reference_class():
    name = "_holorefocus_gpu_test_reference"
    if name not in sys.modules:
        directory = Path(__file__).resolve().parents[1] / "benchmarks/python_reference"
        spec = importlib.util.spec_from_file_location(
            name, directory / "__init__.py", submodule_search_locations=[str(directory)]
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].Hologram


def test_native_gpu_matches_original_pytorch_gpu_when_available(gpu_available):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        synchronize = lambda: torch.cuda.synchronize(device)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        synchronize = torch.mps.synchronize
    else:
        pytest.skip("No supported PyTorch GPU is available")
    image = _image((16, 16))
    native = _hologram(image, "gpu", padding_factor=0.0)
    reference = _torch_gpu_reference_class()(
        image=torch.from_numpy(image), wavelength=532e-9, pixel_pitch=1.07e-6,
        padding_factor=0.0, device=device,
    )
    for depth in (0.005, 0.010, 0.015):
        expected = reference.refocus(depth)
        synchronize()
        _assert_close(native.refocus(depth), expected.cpu().numpy())
