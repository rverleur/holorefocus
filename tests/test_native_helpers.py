"""Small-array checks for the native helpers exposed by the Python modules."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from holorefocus.analysis import compute_minimum_amplitude_projection
from holorefocus.preprocessing import (
    CropRegion,
    apply_apodization,
    build_hann_window,
    crop_to_region,
    normalize_hologram,
    pad_hologram,
)
from holorefocus.propagation import build_rayleigh_sommerfeld_kernel, refocus_stack


def _reference_module(module_name):
    name = "_holorefocus_helpers_reference"
    if name not in sys.modules:
        directory = Path(__file__).resolve().parents[1] / "benchmarks/python_reference"
        spec = importlib.util.spec_from_file_location(
            name,
            directory / "__init__.py",
            submodule_search_locations=[str(directory)],
        )
        assert spec is not None and spec.loader is not None
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
    return importlib.import_module(f"{name}.{module_name}")


reference_preprocessing = _reference_module("preprocessing")
reference_propagation = _reference_module("propagation")
reference_analysis = _reference_module("analysis")


def _numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _typed(value, kind):
    return torch.from_numpy(value) if kind == "torch" else value


def _assert_output_type(value, kind, dtype=np.float32):
    assert isinstance(value, torch.Tensor if kind == "torch" else np.ndarray)
    assert _numpy(value).dtype == dtype
    if kind == "torch":
        assert value.device.type == "cpu"


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (5, 7), (6, 8)])
@pytest.mark.parametrize("kind", ["numpy", "torch"])
def test_native_hann_window_matches_reference(shape, kind):
    expected = reference_preprocessing.build_hann_window(shape, torch.device("cpu"), torch.float32)
    if kind == "torch":
        actual = build_hann_window(shape, torch.device("cpu"), torch.float32)
    else:
        actual = build_hann_window(shape)
    _assert_output_type(actual, kind)
    np.testing.assert_allclose(_numpy(actual), _numpy(expected), rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("shape", [(5, 7), (6, 8)])
@pytest.mark.parametrize("pixel_pitch", [1.07e-6, 100e-9])
@pytest.mark.parametrize("kind", ["numpy", "torch"])
def test_native_kernel_matches_reference_grid_and_complex_square_root(shape, pixel_pitch, kind):
    expected = reference_propagation.build_rayleigh_sommerfeld_kernel(
        shape, wavelength=532e-9, pixel_pitch=pixel_pitch, device=torch.device("cpu")
    )
    device = torch.device("cpu") if kind == "torch" else "cpu"
    actual = build_rayleigh_sommerfeld_kernel(shape, 532e-9, pixel_pitch, device=device)
    _assert_output_type(actual, kind, np.complex64)
    np.testing.assert_allclose(_numpy(actual), _numpy(expected), rtol=2e-7, atol=1e-4)
    if pixel_pitch == 100e-9:
        assert (_numpy(actual).real > 0).any(), "Evanescent components must be represented"


@pytest.mark.parametrize("kind", ["numpy", "torch"])
@pytest.mark.parametrize("background", [
    None,
    np.array([[2.0]], dtype=np.float32),
    np.array([[0.0, -1.0, 2.0], [2.0, 4.0, 1.0]], dtype=np.float32),
])
def test_native_normalization_matches_clamping_and_float32_conversion(kind, background):
    image = np.array([[-2.0, 0.0, 1.0], [2.0, 3.0, 4.0]], dtype=np.float64)
    original = image.copy()
    actual = normalize_hologram(
        _typed(image, kind), None if background is None else _typed(background, kind)
    )
    expected = reference_preprocessing.normalize_hologram(
        torch.from_numpy(image), None if background is None else torch.from_numpy(background)
    )
    _assert_output_type(actual, kind)
    np.testing.assert_array_equal(_numpy(actual), _numpy(expected))
    np.testing.assert_array_equal(image, original)


def test_bfloat16_tensor_normalization_converts_to_float32_before_numpy():
    image = torch.tensor([[-0.5, 0.0, 0.7], [1.1, 2.3, 4.7]], dtype=torch.bfloat16)
    background = torch.tensor([[1.3]], dtype=torch.bfloat16)
    actual = normalize_hologram(image, background)
    expected = reference_preprocessing.normalize_hologram(image, background)
    assert isinstance(actual, torch.Tensor)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["numpy", "torch"])
@pytest.mark.parametrize("apodization", [None, "none", "hann", "HANN"])
def test_native_apodization_matches_reference(kind, apodization):
    image = np.random.default_rng(31).random((7, 9), dtype=np.float32)
    actual = apply_apodization(_typed(image, kind), apodization)
    expected = reference_preprocessing.apply_apodization(torch.from_numpy(image), apodization)
    _assert_output_type(actual, kind)
    np.testing.assert_allclose(_numpy(actual), _numpy(expected), rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("kind", ["numpy", "torch"])
@pytest.mark.parametrize("mode", ["constant", "replicate", "reflect", "circular"])
def test_native_padding_and_two_or_three_dimensional_crop_match_reference(kind, mode):
    image = np.arange(63, dtype=np.float32).reshape(7, 9)
    actual, crop = pad_hologram(
        _typed(image, kind), 0.2, mode=mode, constant_value=0.35, use_next_power_of_two=True
    )
    expected, reference_crop = reference_preprocessing.pad_hologram(
        torch.from_numpy(image), 0.2, mode=mode, constant_value=0.35, use_next_power_of_two=True
    )
    _assert_output_type(actual, kind)
    assert (crop.top, crop.bottom, crop.left, crop.right) == (
        reference_crop.top, reference_crop.bottom, reference_crop.left, reference_crop.right
    )
    assert (crop.height, crop.width) == image.shape
    np.testing.assert_array_equal(_numpy(actual), _numpy(expected))
    np.testing.assert_array_equal(_numpy(crop_to_region(actual, crop)), image)
    stacked = torch.stack([actual, actual]) if kind == "torch" else np.stack([actual, actual])
    np.testing.assert_array_equal(_numpy(crop_to_region(stacked, crop)), np.stack([image, image]))


@pytest.mark.parametrize("kind", ["numpy", "torch"])
@pytest.mark.parametrize("depth_kind", ["numpy", "torch"])
@pytest.mark.parametrize("scalar", [False, True])
def test_native_low_level_refocus_accepts_scalar_and_vector_depths(kind, depth_kind, scalar):
    image = torch.from_numpy(np.random.default_rng(17).random((9, 11), dtype=np.float32))
    spectrum = torch.fft.fft2(image)
    kernel = reference_propagation.build_rayleigh_sommerfeld_kernel(
        tuple(image.shape), 532e-9, 1.07e-6, device=torch.device("cpu")
    )
    depths = np.array(0.005 if scalar else [0.0, 0.005, 0.015], dtype=np.float32)
    actual = refocus_stack(
        _typed(spectrum.numpy(), kind),
        _typed(kernel.numpy(), kind),
        _typed(depths, depth_kind),
        threads=2,
    )
    expected = reference_propagation.refocus_stack(spectrum, kernel, torch.from_numpy(depths))
    _assert_output_type(actual, kind)
    assert actual.shape == (1 if scalar else 3, 9, 11)
    np.testing.assert_allclose(_numpy(actual), _numpy(expected), rtol=2e-4, atol=2e-5)


@pytest.mark.parametrize("kind", ["numpy", "torch"])
@pytest.mark.parametrize("batch_size", [1, 2, 8])
@pytest.mark.parametrize("bounds", [(0.0, 0.0078125, 5), (0.001, 0.05, 7)])
def test_native_low_level_projection_preserves_cropping_and_depth_map(kind, batch_size, bounds):
    image = torch.from_numpy(np.random.default_rng(74).random((7, 9), dtype=np.float32))
    padded, reference_crop = reference_preprocessing.pad_hologram(
        image, 0.2, mode="replicate", use_next_power_of_two=True
    )
    spectrum = torch.fft.fft2(padded)
    kernel = reference_propagation.build_rayleigh_sommerfeld_kernel(
        tuple(padded.shape), 532e-9, 1.07e-6, device=torch.device("cpu")
    )
    crop = CropRegion(reference_crop.top, reference_crop.bottom, reference_crop.left, reference_crop.right)
    min_depth, max_depth, steps = bounds
    actual = compute_minimum_amplitude_projection(
        _typed(spectrum.numpy(), kind), _typed(kernel.numpy(), kind), crop,
        min_depth, max_depth, steps=steps, batch_size=batch_size, threads=2,
    )
    expected = reference_analysis.compute_minimum_amplitude_projection(
        spectrum, kernel, reference_crop, min_depth, max_depth, steps=steps, batch_size=batch_size
    )
    assert isinstance(actual, np.ndarray)
    assert actual.shape == (7, 9, 2)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual[..., 0], expected[..., 0], rtol=2e-4, atol=2e-5)
    np.testing.assert_array_equal(actual[..., 1], expected[..., 1])


def test_native_low_level_helpers_reject_incompatible_shapes_and_out_of_bounds_crop():
    spectrum = np.ones((5, 7), dtype=np.complex64)
    with pytest.raises(ValueError):
        refocus_stack(spectrum, np.zeros((7, 5), dtype=np.complex64), [0.0], threads=2)
    with pytest.raises(ValueError):
        compute_minimum_amplitude_projection(
            spectrum, np.zeros_like(spectrum), CropRegion(0, 6, 0, 7),
            0.0, 0.0, steps=1, batch_size=1, threads=2,
        )
