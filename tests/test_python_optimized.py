"""Check PyTorch spatial-row pruning against the unchanged implementation."""

from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from benchmarks.benchmark_refocus import _reference_class
from benchmarks.python_optimized import Hologram


ReferenceHologram = _reference_class()


@pytest.fixture(params=["cpu", "gpu"])
def execution_device(request):
    if request.param == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if os.environ.get("HOLOREFOCUS_TEST_GPU") == "1":
        pytest.fail("This run requires a supported PyTorch GPU")
    pytest.skip("No supported PyTorch GPU is available")


@pytest.fixture(params=["pruned", "separable_full"])
def fft_strategy(request):
    return request.param


def _image(shape=(11, 17)):
    return torch.from_numpy(np.random.default_rng(840).random(shape, dtype=np.float32))


def _pair(image, device, strategy, *, first_axis="x", contiguous_fft=False, **options):
    options = {
        "wavelength": 532e-9,
        "pixel_pitch": 1.07e-6,
        "padding_factor": 0.5,
        "device": device,
        **options,
    }
    return (
        Hologram(
            image=image, fft_strategy=strategy,
            first_axis=first_axis, contiguous_fft=contiguous_fft, **options,
        ),
        ReferenceHologram(image=image, **options),
    )


def _assert_close(actual, expected):
    assert isinstance(actual, torch.Tensor)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.float32
    assert actual.device == expected.device
    # CPU conversion waits for asynchronous GPU work before checking values.
    actual_array = actual.detach().cpu().numpy()
    expected_array = expected.detach().cpu().numpy()
    assert np.isfinite(actual_array).all()
    np.testing.assert_allclose(actual_array, expected_array, rtol=1e-4, atol=2e-5)
    difference = actual_array.astype(np.float64) - expected_array
    rmse = np.sqrt(np.mean(difference * difference))
    reference_rms = np.sqrt(np.mean(expected_array.astype(np.float64) ** 2))
    normalized_rmse = float(rmse / max(reference_rms, np.finfo(np.float32).tiny))
    assert normalized_rmse <= 1e-5, normalized_rmse


@pytest.mark.parametrize("shape,padding_factor", [((7, 9), 0.25), ((11, 17), 0.5), ((8, 12), 0.0)])
def test_pytorch_optimized_refocus_preserves_rectangular_crops_and_depth_shapes(
    execution_device, fft_strategy, shape, padding_factor
):
    actual, expected = _pair(
        _image(shape), execution_device, fft_strategy,
        padding_factor=padding_factor, depth=0.005,
    )
    assert actual.original_shape == expected.original_shape == shape
    assert actual.padded_shape == expected.padded_shape
    assert actual.crop_region == expected.crop_region
    _assert_close(actual.refocused_hologram, expected.refocused_hologram)
    for depths in (0.0, 0.005, -0.015, [0.0, 0.005, 0.015], torch.tensor(0.010)):
        result = actual.refocus(depths)
        reference = expected.refocus(depths)
        _assert_close(result, reference)
        torch.testing.assert_close(actual.current_depths, expected.current_depths)
        assert actual.refocused_hologram is result


def test_pytorch_optimized_keeps_inputs_and_previous_results_independent(execution_device, fft_strategy):
    image = _image()
    input_snapshot = image.clone()
    actual, expected = _pair(image, execution_device, fft_strategy, apodization=None)
    first = actual.refocus(0.005)
    saved = first.detach().cpu().clone()
    actual.refocus([0.010, 0.015])
    torch.testing.assert_close(first.cpu(), saved, rtol=0, atol=0)
    torch.testing.assert_close(image, input_snapshot, rtol=0, atol=0)
    _assert_close(first, expected.refocus(0.005))


@pytest.mark.parametrize("first_axis,contiguous_fft", [("y", True), ("y", False), ("x", True), ("x", False)])
def test_pytorch_optimized_axis_order_and_layout_preserve_asymmetric_crop(
    execution_device, fft_strategy, first_axis, contiguous_fft
):
    actual, expected = _pair(
        _image((11, 17)), execution_device, fft_strategy,
        first_axis=first_axis, contiguous_fft=contiguous_fft,
    )
    assert actual.padded_shape == (32, 64)
    assert (actual.crop_region.top, actual.crop_region.left) == (5, 8)
    depths = [0.0, 0.005, -0.015]
    _assert_close(actual.refocus(depths), expected.refocus(depths))


def test_pytorch_optimized_accepts_generator_depths(execution_device, fft_strategy):
    actual, expected = _pair(_image((7, 9)), execution_device, fft_strategy)
    depths = [0.0, 0.005, -0.015]
    result = actual.refocus(depth for depth in depths)
    reference = expected.refocus(depth for depth in depths)
    assert result.shape == (3, 7, 9)
    _assert_close(result, reference)
    with pytest.raises(ValueError):
        actual.refocus(iter(()))


def test_pytorch_optimized_preserves_complex_evanescent_components(execution_device, fft_strategy):
    actual, expected = _pair(
        _image((8, 16)), execution_device, fft_strategy,
        pixel_pitch=100e-9, padding_factor=0.0, apodization=None,
    )
    # Shallow signed depths keep the reference's growing evanescent exponential finite.
    depths = [-2e-8, 0.0, 2e-8]
    _assert_close(actual.refocus(depths), expected.refocus(depths))


def test_pytorch_optimized_projection_matches_reference_and_first_depth_ties(execution_device, fft_strategy):
    actual, expected = _pair(
        _image((7, 9)), execution_device, fft_strategy,
        first_axis="y", contiguous_fft=True,
    )
    for batch_size in (1, 3):
        result = actual.minimum_amplitude_projection(0.0, 0.0078125, steps=5, batch_size=batch_size)
        reference = expected.minimum_amplitude_projection(0.0, 0.0078125, steps=5, batch_size=batch_size)
        assert isinstance(result, np.ndarray)
        assert actual.minimum_projection is result
        np.testing.assert_allclose(result[..., 0], reference[..., 0], rtol=1e-4, atol=2e-5)
        np.testing.assert_array_equal(result[..., 1], reference[..., 1])
    zero, _ = _pair(torch.zeros((5, 7)), execution_device, fft_strategy)
    tied = zero.minimum_amplitude_projection(0.001953125, 0.0078125, steps=4, batch_size=2)
    np.testing.assert_array_equal(tied[..., 0], np.zeros((5, 7), dtype=np.float32))
    np.testing.assert_array_equal(tied[..., 1], np.full((5, 7), 0.001953125, dtype=np.float32))
