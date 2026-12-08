"""Numerical and API checks against the frozen pre-port Python implementation."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from holorefocus import Hologram


def _load_reference_class():
    package_dir = Path(__file__).resolve().parents[1] / "benchmarks/python_reference"
    name = "_holorefocus_parity_reference"
    spec = importlib.util.spec_from_file_location(
        name,
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.Hologram


ReferenceHologram = _load_reference_class()


def _numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _image(shape=(9, 11)):
    return np.random.default_rng(412).random(shape, dtype=np.float32)


def _pair(image=None, **options):
    if image is None:
        image = _image()
    options = {
        "wavelength": 532e-9,
        "pixel_pitch": 1.07e-6,
        "padding_factor": 0.25,
        "device": "cpu",
        **options,
    }
    tensor = torch.from_numpy(image.copy())
    return (
        Hologram(image=tensor, threads=2, **options),
        ReferenceHologram(image=tensor, **options),
    )


def _assert_close(actual, expected, *, rtol=2e-4, atol=2e-5):
    actual = _numpy(actual)
    expected = _numpy(expected)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("shape", [(5, 7), (6, 8), (1, 7), (7, 1), (1, 1)])
@pytest.mark.parametrize("power_of_two", [False, True])
def test_refocus_matches_reference_for_odd_even_and_singleton_axes(shape, power_of_two):
    actual, expected = _pair(_image(shape), use_next_power_of_two=power_of_two)
    assert actual.original_shape == expected.original_shape == shape
    assert actual.padded_shape == expected.padded_shape
    for depths in (0.0, 0.005, [0.0, 0.005, 0.015]):
        result = actual.refocus(depths)
        assert isinstance(result, torch.Tensor)
        assert result.device.type == "cpu"
        _assert_close(result, expected.refocus(depths))


@pytest.mark.parametrize("mode", ["constant", "replicate", "reflect", "circular"])
@pytest.mark.parametrize("power_of_two", [False, True])
def test_padding_modes_and_crop_match_reference(mode, power_of_two):
    actual, expected = _pair(
        _image((7, 9)),
        padding_factor=0.2,
        padding_mode=mode,
        padding_value=0.35,
        use_next_power_of_two=power_of_two,
        apodization=None,
    )
    assert actual.padded_shape == expected.padded_shape
    _assert_close(actual.refocus([0.0, 0.007, 0.013]), expected.refocus([0.0, 0.007, 0.013]))


@pytest.mark.parametrize("apodization", [None, "none", "hann", "HANN"])
def test_zero_depth_reconstructs_normalized_and_windowed_input(apodization):
    image = _image((7, 9))
    background = torch.full((7, 9), 2.0)
    actual, expected = _pair(
        image,
        background=background,
        apodization=apodization,
        padding_factor=0.0,
        use_next_power_of_two=False,
    )
    independent_expected = image / np.float32(2.0)
    if apodization is not None and apodization.lower() == "hann":
        window = np.outer(np.hanning(7), np.hanning(9)).astype(np.float32)
        independent_expected *= window
    _assert_close(actual.refocus(0), independent_expected, rtol=1e-5, atol=2e-6)
    _assert_close(actual.refocus(0), expected.refocus(0), rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("background", [
    np.array([[2.0]], dtype=np.float32),
    np.array([[0.0]], dtype=np.float32),
    np.array([[2.0, 0.0, -1.0], [1.0, 3.0, 4.0]], dtype=np.float32),
])
def test_background_normalization_and_clamping_match_reference(background):
    image = np.array([[-2.0, 0.0, 1.0], [2.0, 3.0, 4.0]], dtype=np.float32)
    actual, expected = _pair(
        image,
        background=torch.from_numpy(background),
        apodization=None,
        padding_factor=0.0,
        use_next_power_of_two=False,
    )
    np.testing.assert_array_equal(_numpy(actual.raw_hologram), _numpy(expected.raw_hologram))
    assert (_numpy(actual.raw_hologram) >= 0).all()


def test_single_depth_and_flattened_depth_tensor_keep_api_shapes():
    actual, expected = _pair()
    for depth in (0, 0.005, [0.005], torch.tensor(0.005), torch.tensor([0.005])):
        result = actual.refocus(depth)
        assert result.shape == actual.original_shape
        _assert_close(result, expected.refocus(depth))
    depths = torch.tensor([[0.0, 0.005], [0.010, 0.015]], dtype=torch.float32)
    result = actual.refocus(depths)
    assert result.shape == (4, *actual.original_shape)
    _assert_close(result, expected.refocus(depths))


def test_constructor_depth_and_negative_depth_match_reference():
    actual, expected = _pair(depth=0.005)
    _assert_close(actual.refocused_hologram, expected.refocused_hologram)
    _assert_close(actual.refocus(-0.005), expected.refocus(-0.005))


def test_evanescent_frequencies_preserve_the_reference_complex_kernel():
    actual, expected = _pair(
        pixel_pitch=100e-9,
        padding_factor=0.0,
        use_next_power_of_two=False,
        apodization=None,
    )
    # These shallow depths exercise a negative square-root argument without
    # overflowing the reference's positive-depth evanescent exponential.
    depths = [-2e-8, 0.0, 2e-8]
    result = actual.refocus(depths)
    assert np.isfinite(_numpy(result)).all()
    _assert_close(result, expected.refocus(depths), rtol=2e-5, atol=2e-6)


def test_noncontiguous_tensor_input_is_supported():
    image = _image((11, 9)).T
    assert not image.flags.c_contiguous
    tensor = torch.from_numpy(image)
    options = dict(wavelength=532e-9, pixel_pitch=1.07e-6, device="cpu", padding_factor=0.25)
    actual = Hologram(image=tensor, threads=2, **options)
    expected = ReferenceHologram(image=tensor, **options)
    _assert_close(actual.refocus([0.0, 0.005]), expected.refocus([0.0, 0.005]))


@pytest.mark.parametrize("batch_size", [1, 2, 10])
def test_projection_matches_reference_and_brute_force_depth_stack(batch_size):
    actual, expected = _pair()
    # Exactly representable depths avoid linspace rounding ambiguity in this test.
    depths = np.linspace(0.0, 0.0078125, 5, dtype=np.float32)
    stack = _numpy(actual.refocus(depths.tolist()))
    result = actual.minimum_amplitude_projection(
        float(depths[0]), float(depths[-1]), steps=len(depths), batch_size=batch_size
    )
    reference = expected.minimum_amplitude_projection(
        float(depths[0]), float(depths[-1]), steps=len(depths), batch_size=batch_size
    )
    assert isinstance(result, np.ndarray)
    assert result.shape == (*actual.original_shape, 2)
    _assert_close(result[..., 0], reference[..., 0])
    np.testing.assert_array_equal(result[..., 1], reference[..., 1])
    _assert_close(result[..., 0], stack.min(axis=0))
    np.testing.assert_array_equal(result[..., 1], depths[stack.argmin(axis=0)])


@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_projection_ties_choose_the_first_depth_across_batches(batch_size):
    actual, _ = _pair(np.zeros((5, 7), dtype=np.float32))
    result = actual.minimum_amplitude_projection(
        0.001953125, 0.0078125, steps=4, batch_size=batch_size
    )
    np.testing.assert_array_equal(result[..., 0], np.zeros((5, 7), dtype=np.float32))
    np.testing.assert_array_equal(result[..., 1], np.full((5, 7), 0.001953125, dtype=np.float32))


@pytest.mark.parametrize("numpy_input", [False, True])
def test_refocus_does_not_mutate_input_or_previously_returned_output(numpy_input):
    image = _image()
    original_image = image.copy()
    input_value = image if numpy_input else torch.from_numpy(image)
    actual = Hologram(
        image=input_value,
        wavelength=532e-9,
        pixel_pitch=1.07e-6,
        padding_factor=0.25,
        device="cpu",
        threads=2,
    )
    earlier = actual.refocus(0.005)
    expected_type = np.ndarray if numpy_input else torch.Tensor
    assert isinstance(earlier, expected_type)
    snapshot = _numpy(earlier).copy()
    actual.refocus(0.015)
    actual.minimum_amplitude_projection(0.0, 0.0078125, steps=3, batch_size=2)
    np.testing.assert_array_equal(_numpy(earlier), snapshot)
    np.testing.assert_array_equal(image, original_image)


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_rust_backend_rejects_non_cpu_devices(device):
    with pytest.raises(ValueError, match="[Cc][Pp][Uu]"):
        Hologram(image=_image(), wavelength=532e-9, pixel_pitch=1.07e-6, device=device)


@pytest.mark.parametrize("depths", [[], torch.tensor([])])
def test_empty_depth_input_is_rejected(depths):
    actual, _ = _pair()
    with pytest.raises(ValueError):
        actual.refocus(depths)


@pytest.mark.parametrize("steps,batch_size", [(0, 1), (1, 0), (-1, 2)])
def test_invalid_projection_counts_are_rejected(steps, batch_size):
    actual, _ = _pair()
    with pytest.raises(ValueError):
        actual.minimum_amplitude_projection(0.0, 0.01, steps=steps, batch_size=batch_size)


def test_numpy_api_runs_when_torch_imports_are_unavailable():
    script = """
import sys

class BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ModuleNotFoundError('torch deliberately unavailable for NumPy API test')
        return None

sys.meta_path.insert(0, BlockTorch())
import numpy as np
from holorefocus import Hologram

image = np.ones((5, 7), dtype=np.float32)
hologram = Hologram(image=image, wavelength=532e-9, pixel_pitch=1.07e-6,
                   device='cpu', threads=2, padding_factor=0.0,
                   use_next_power_of_two=False, apodization=None)
result = hologram.refocus([0.0, 0.005])
assert isinstance(result, np.ndarray)
assert result.shape == (2, 5, 7)
assert result.dtype == np.float32
assert np.isfinite(result).all()
projection = hologram.minimum_amplitude_projection(0.0, 0.0, steps=1)
assert projection.shape == (5, 7, 2)
assert 'torch' not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
