"""Public input/output contracts, with hardware checks explicitly opt-in."""

import gc
import inspect
import os
import weakref

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from holorefocus import DimensionlessHologram, Hologram


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "gpu",
            marks=pytest.mark.skipif(
                os.environ.get("HOLOREFOCUS_TEST_GPU") != "1",
                reason="Set HOLOREFOCUS_TEST_GPU=1 for hardware API checks",
            ),
        ),
    ]
)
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
            wavelength=532e-9,
            pixel_pitch=1.07e-6,
            padding_factor=0.0,
            fft_size="exact",
            apodization=None,
            device=device,
        )
        defaults.update(options)
        if image is None:
            image = np.arange(48, dtype=np.float32).reshape(8, 6) / 48
        return Hologram(image, **defaults)

    return make


@pytest.mark.parametrize(
    "kind", ["float64", "uint16", "fortran", "reversed", "readonly", "tensor64"]
)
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
    result = hologram.refocus(0.0, output="numpy")
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=2e-5)
    np.testing.assert_array_equal(np.asarray(image), original)


def test_prepared_image_does_not_alias_numpy_input(make_hologram):
    image = np.ones((8, 6), dtype=np.float32)
    hologram = make_hologram(image)
    image[:] = 9
    np.testing.assert_allclose(
        hologram.refocus(0.0, output="numpy"), np.ones_like(image), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize(
    "depth,is_scalar",
    [
        (0.003, True),
        (np.float32(0.003), True),
        (np.array(0.003), True),
        (torch.tensor(0.003, dtype=torch.float64), True),
        ([0.003], False),
        (np.array([0.003]), False),
        (torch.tensor([0.003], dtype=torch.float64), False),
    ],
)
def test_depth_input_rank_controls_output_shape(make_hologram, depth, is_scalar):
    hologram = make_hologram()
    result = hologram.refocus(depth)
    assert result.shape == (
        hologram.original_shape if is_scalar else (1, *hologram.original_shape)
    )
    assert result.dtype == torch.float32
    assert result.device == hologram.device


@pytest.mark.parametrize("count", [1, 2])
def test_depth_generator_is_consumed_once_and_returns_a_stack(make_hologram, count):
    consumed = []

    def depths():
        for depth in (0.001, 0.003)[:count]:
            consumed.append(depth)
            yield depth

    hologram = make_hologram()
    result = hologram.refocus(depths())
    assert consumed == [0.001, 0.003][:count]
    assert result.shape == (count, *hologram.original_shape)


def test_constructor_only_prepares_caches(make_hologram, monkeypatch):
    def unexpected_render(*args, **kwargs):
        raise AssertionError("Construction must not refocus the image")

    monkeypatch.setattr(Hologram, "refocus", unexpected_render)
    hologram = make_hologram()
    assert (
        hologram.core.spectrum.shape
        == hologram.core.unit_kernel.shape
        == hologram.padded_shape
    )
    for old_attribute in (
        "raw_hologram",
        "windowed_hologram",
        "padded_hologram",
        "current_depths",
        "refocused_hologram",
        "minimum_projection",
    ):
        assert not hasattr(hologram, old_attribute)


@pytest.mark.parametrize("operation", ["refocus", "projection"])
def test_engine_does_not_retain_returned_output_graphs(make_hologram, operation):
    image = torch.ones((8, 6), dtype=torch.float32, requires_grad=True)
    hologram = make_hologram(image)
    if operation == "refocus":
        result = hologram.refocus(0.003)
    else:
        result = hologram.minimum_amplitude_projection(0.001, 0.003, steps=2)
    assert result.requires_grad
    reference = weakref.ref(result)
    del result
    gc.collect()
    assert reference() is None


def test_host_scalar_depth_validation_does_not_query_tensor_values(
    make_hologram, monkeypatch
):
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
    image = (
        torch.linspace(0.1, 1.0, 48, dtype=torch.float64).reshape(8, 6).requires_grad_()
    )
    hologram = make_hologram(image)
    hologram.refocus(0.003).square().mean().backward()
    assert image.grad is not None
    assert bool(torch.isfinite(image.grad).all())
    assert bool((image.grad != 0).any())


def test_projection_output_choices_and_first_depth_ties(make_hologram):
    hologram = make_hologram(np.zeros((8, 6), dtype=np.float32))
    tensor = hologram.minimum_amplitude_projection(0.005, 0.015, steps=4)
    array = hologram.minimum_amplitude_projection(
        0.005,
        0.015,
        steps=4,
        batch_size=2,
        output="numpy",
    )
    assert isinstance(array, np.ndarray) and array.dtype == np.float32
    assert isinstance(tensor, torch.Tensor) and tensor.device == hologram.device
    assert tensor.dtype == torch.float32 and array.shape == (8, 6, 2)
    np.testing.assert_array_equal(array, tensor.cpu().numpy())
    np.testing.assert_array_equal(array[..., 0], np.zeros((8, 6), dtype=np.float32))
    np.testing.assert_array_equal(
        array[..., 1], np.full((8, 6), 0.005, dtype=np.float32)
    )


@pytest.mark.parametrize(
    "depth",
    [
        np.nan,
        np.inf,
        1e50,
        np.array([np.nan]),
        torch.tensor([float("inf")]),
        [],
        np.array([]),
        1j,
        [[0.003]],
        np.array([[0.003]]),
        torch.tensor([[0.003]]),
    ],
)
def test_invalid_depths_are_rejected(make_hologram, depth):
    hologram = make_hologram()
    with pytest.raises(ValueError, match="depth"):
        hologram.refocus(depth)


@pytest.mark.parametrize(
    "image",
    [
        np.ones((2, 3, 4)),
        np.empty((0, 3)),
        np.empty((3, 0)),
        np.array(1.0),
        np.ones((2, 3), dtype=np.complex64),
        torch.ones((2, 3), dtype=torch.complex64),
    ],
)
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


def test_signatures_require_explicit_configuration_and_projection_sampling():
    image = np.ones((2, 2), dtype=np.float32)
    with pytest.raises(TypeError):
        Hologram(image, 532e-9, 1.07e-6)
    with pytest.raises(TypeError):
        Hologram(image, wavelength=532e-9, pixel_pitch=1.07e-6, depth=0.0)
    constructor = inspect.signature(Hologram).parameters
    assert constructor["wavelength"].kind is inspect.Parameter.KEYWORD_ONLY
    assert constructor["pixel_pitch"].kind is inspect.Parameter.KEYWORD_ONLY
    assert constructor["device"].default == "auto"
    assert constructor["fft_size"].default == "auto"
    assert "use_next_power_of_two" not in constructor
    projection = inspect.signature(Hologram.minimum_amplitude_projection).parameters
    assert projection["steps"].kind is inspect.Parameter.KEYWORD_ONLY
    assert projection["steps"].default is inspect.Parameter.empty
    assert projection["batch_size"].default == 1
    assert projection["output"].default == "tensor"


def test_auto_fallback_and_explicit_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises((TypeError, ValueError)):
        DimensionlessHologram._select_device(None)
    assert DimensionlessHologram._select_device("auto") == torch.device("cpu")
    assert DimensionlessHologram._select_device(torch.device("cpu")) == torch.device(
        "cpu"
    )
    with pytest.raises(RuntimeError, match="No CUDA or MPS GPU"):
        DimensionlessHologram._select_device("gpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert DimensionlessHologram._select_device("auto") == torch.device("cuda")
    assert DimensionlessHologram._select_device("gpu") == torch.device("cuda")
    assert DimensionlessHologram._select_device("cpu") == torch.device("cpu")
