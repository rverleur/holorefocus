"""Public input/output contracts, with hardware checks explicitly opt-in."""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from holorefocus import Hologram


@pytest.fixture(params=[
    "cpu",
    pytest.param("gpu", marks=pytest.mark.skipif(
        os.environ.get("HOLOREFOCUS_TEST_GPU") != "1",
        reason="Set HOLOREFOCUS_TEST_GPU=1 for hardware API checks",
    )),
])
def device(request):
    if request.param == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    pytest.fail("HOLOREFOCUS_TEST_GPU=1 requires a CUDA or MPS GPU")


@pytest.fixture
def make_hologram(device):
    def make(image=None, **options):
        defaults = dict(
            wavelength=532e-9, pixel_pitch=1.07e-6,
            padding_factor=0.0, use_next_power_of_two=False,
            apodization=None, device=device,
        )
        defaults.update(options)
        if image is None:
            image = np.arange(48, dtype=np.float32).reshape(8, 6) / 48
        return Hologram(image, **defaults)
    return make


@pytest.mark.parametrize("kind", ["float64", "uint16", "fortran", "reversed", "readonly", "tensor64"])
def test_images_and_backgrounds_are_float32_without_mutating_input(make_hologram, kind):
    image = np.arange(48, dtype=np.float64).reshape(8, 6) - 12
    background = np.full((8, 6), 2.0, dtype=np.float64)
    if kind == "uint16":
        image = np.arange(48, dtype=np.uint16).reshape(8, 6)
    elif kind == "fortran":
        image = np.asfortranarray(image)
    elif kind == "reversed":
        image = image.astype(np.float32)[:, ::-1]
        background = background.astype(np.float32)[::-1]
    elif kind == "readonly":
        image = image.astype(np.float32)
        background = background.astype(np.float32)
        image.setflags(write=False)
        background.setflags(write=False)
    elif kind == "tensor64":
        image = torch.from_numpy(image)
        background = torch.from_numpy(background)
    original = np.asarray(image).copy()
    hologram = make_hologram(image, background=background)
    expected = np.maximum(original.astype(np.float32) / 2, 0)
    assert hologram.raw_hologram.dtype == torch.float32
    np.testing.assert_array_equal(hologram.raw_hologram.cpu().numpy(), expected)
    np.testing.assert_array_equal(np.asarray(image), original)


def test_prepared_image_does_not_alias_numpy_input(make_hologram):
    image = np.ones((8, 6), dtype=np.float32)
    hologram = make_hologram(image)
    image[:] = 9
    np.testing.assert_array_equal(hologram.raw_hologram.cpu().numpy(), np.ones_like(image))


@pytest.mark.parametrize("depth", [
    0.003, np.float32(0.003), np.array(0.003), np.array([0.003]),
    torch.tensor([0.003], dtype=torch.float64),
])
def test_scalar_and_singleton_depths_keep_legacy_shape(make_hologram, depth):
    hologram = make_hologram()
    result = hologram.refocus(depth)
    assert result.shape == hologram.original_shape
    assert result.dtype == torch.float32
    assert result.device == hologram.device


def test_depth_generator_is_consumed_once_in_constructor(make_hologram):
    consumed = []
    def depths():
        for depth in (0.001, 0.003):
            consumed.append(depth)
            yield depth
    hologram = make_hologram(depth=depths())
    assert consumed == [0.001, 0.003]
    assert hologram.refocused_hologram.shape == (2, *hologram.original_shape)


def test_host_scalar_depth_validation_does_not_query_tensor_values(make_hologram, monkeypatch):
    hologram = make_hologram()
    def unexpected_tensor_validation(*args, **kwargs):
        raise AssertionError("Scalar depth validation should stay on the host")
    monkeypatch.setattr(torch, "isfinite", unexpected_tensor_validation)
    result = hologram.refocus(0.003)
    assert result.shape == hologram.original_shape


def test_numpy_and_tensor_outputs_match_and_survive_later_calls(make_hologram):
    hologram = make_hologram()
    depths = np.array([0.001, 0.003], dtype=np.float64)
    tensor = hologram.refocus(depths)
    expected = tensor.detach().cpu().numpy().copy()
    array = hologram.refocus(depths, output="numpy")
    assert isinstance(array, np.ndarray) and array.dtype == np.float32
    np.testing.assert_allclose(array, expected, rtol=1e-6, atol=1e-7)
    hologram.refocus(0.02)
    np.testing.assert_array_equal(tensor.detach().cpu().numpy(), expected)
    np.testing.assert_allclose(array, expected, rtol=1e-6, atol=1e-7)


def test_refocus_preserves_tensor_autograd(make_hologram):
    image = torch.linspace(0.1, 1.0, 48, dtype=torch.float64).reshape(8, 6).requires_grad_()
    hologram = make_hologram(image)
    hologram.refocus(0.003).square().mean().backward()
    assert image.grad is not None
    assert bool(torch.isfinite(image.grad).all())
    assert bool((image.grad != 0).any())


def test_projection_output_choices_and_first_depth_ties(make_hologram):
    hologram = make_hologram(np.zeros((8, 6), dtype=np.float32))
    array = hologram.minimum_amplitude_projection(0.005, 0.015, steps=4, batch_size=2)
    tensor = hologram.minimum_amplitude_projection(
        0.005, 0.015, steps=4, batch_size=2, output="tensor",
    )
    assert isinstance(array, np.ndarray) and array.dtype == np.float32
    assert isinstance(tensor, torch.Tensor) and tensor.device == hologram.device
    assert tensor.dtype == torch.float32 and array.shape == (8, 6, 2)
    np.testing.assert_array_equal(array, tensor.cpu().numpy())
    np.testing.assert_array_equal(array[..., 0], np.zeros((8, 6), dtype=np.float32))
    np.testing.assert_array_equal(array[..., 1], np.full((8, 6), 0.005, dtype=np.float32))


@pytest.mark.parametrize("depth", [np.nan, np.inf, 1e50, np.array([np.nan]), torch.tensor([float("inf")]), [], np.array([]), 1j])
def test_invalid_depths_are_rejected(make_hologram, depth):
    hologram = make_hologram()
    with pytest.raises(ValueError, match="depth"):
        hologram.refocus(depth)


@pytest.mark.parametrize("image", [
    np.ones((2, 3, 4)), np.empty((0, 3)), np.empty((3, 0)), np.array(1.0),
    np.ones((2, 3), dtype=np.complex64), torch.ones((2, 3), dtype=torch.complex64),
])
def test_invalid_images_are_rejected(make_hologram, image):
    with pytest.raises(ValueError, match="image"):
        make_hologram(image)


def test_complex_and_wrong_shaped_backgrounds_are_rejected(make_hologram):
    with pytest.raises(ValueError, match="background"):
        make_hologram(background=np.ones((8, 6), dtype=np.complex64))
    with pytest.raises(ValueError, match="background"):
        make_hologram(background=np.ones((3, 4)))


@pytest.mark.parametrize("name", ["wavelength", "pixel_pitch"])
@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf, np.complex64(1 + 2j)])
def test_invalid_optical_parameters_are_rejected(make_hologram, name, value):
    with pytest.raises(ValueError, match=name):
        make_hologram(**{name: value})


def test_output_choice_is_explicit(make_hologram):
    hologram = make_hologram()
    with pytest.raises(ValueError, match="output"):
        hologram.refocus(0.01, output="array")
    with pytest.raises(ValueError, match="output"):
        hologram.minimum_amplitude_projection(0, 0, steps=1, output="array")


def test_auto_fallback_and_explicit_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert Hologram._select_device(None) == torch.device("cpu")
    assert Hologram._select_device("auto") == torch.device("cpu")
    assert Hologram._select_device(torch.device("cpu")) == torch.device("cpu")
    with pytest.raises(RuntimeError, match="No CUDA or MPS GPU"):
        Hologram._select_device("gpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert Hologram._select_device("auto") == torch.device("cuda")
    assert Hologram._select_device("gpu") == torch.device("cuda")
    assert Hologram._select_device("cpu") == torch.device("cpu")
