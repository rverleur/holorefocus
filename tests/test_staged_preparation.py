"""Deferred axis padding must preserve the original complete padded FFT."""

import os

import numpy as np
import pytest
import torch

from benchmarks.padding_reference.preprocessing import (
    apply_apodization as reference_apodization,
)
from benchmarks.padding_reference.preprocessing import (
    normalize_hologram as reference_normalization,
)
from benchmarks.padding_reference.preprocessing import (
    pad_hologram as reference_padding,
)
from holorefocus import DimensionlessHologram, Hologram
from holorefocus.preprocessing import prepare_spectrum

PADDING_CASES = [
    ("replicate", 0.0),
    ("reflect", 0.0),
    ("circular", 0.0),
    ("constant", 0.0),
    ("constant", 3.25),
    ("constant", -2.5),
]


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "cpu":
        return torch.device("cpu")
    if os.environ.get("HOLOREFOCUS_TEST_GPU") != "1":
        pytest.skip("Set HOLOREFOCUS_TEST_GPU=1 for hardware preparation checks")
    selected = DimensionlessHologram._select_device("auto")
    if selected.type == "cpu":
        pytest.fail("A CUDA or MPS GPU is required for this run")
    return selected


def image_for(shape, device):
    values = np.random.default_rng(407).uniform(-1, 2, shape).astype(np.float32)
    # Nonzero, varying edges expose incorrect reflection/wrapping that Hann
    # apodization or zero-edge fixtures could otherwise conceal.
    return torch.from_numpy(values).to(device)


def region_tuple(region):
    return region.top, region.bottom, region.left, region.right


def fully_padded_spectrum(image, factor, mode, value, next_power):
    padded, region = reference_padding(
        image,
        factor,
        mode=mode,
        constant_value=value,
        use_next_power_of_two=next_power,
    )
    return torch.fft.fft2(padded), region


@pytest.mark.parametrize("mode,value", PADDING_CASES)
@pytest.mark.parametrize(
    "shape,factor,next_power",
    [
        ((7, 11), 0.25, True),
        ((11, 7), 0.4, True),
        ((5, 9), 0.2, False),
        ((8, 16), 0.0, False),
        ((1, 7), 0.0, True),
        ((7, 1), 0.0, True),
        ((1, 1), 0.0, False),
    ],
)
def test_staged_spectrum_matches_two_stage_full_padding(
    device, mode, value, shape, factor, next_power
):
    image = image_for(shape, device)
    original = image.clone()
    expected, expected_region = fully_padded_spectrum(
        image, factor, mode, value, next_power
    )
    actual, actual_region = prepare_spectrum(
        image,
        factor,
        mode=mode,
        constant_value=value,
        fft_size="power2" if next_power else "exact",
    )
    assert actual.dtype == torch.complex64
    assert actual.device == image.device
    assert actual.shape == expected.shape
    assert region_tuple(actual_region) == region_tuple(expected_region)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(image, original, rtol=0, atol=0)


@pytest.mark.parametrize("apodization", [None, "hann"])
def test_mps_power_of_two_spectrum_preserves_complex_fft_path(device, apodization):
    if device.type != "mps":
        pytest.skip("Regression for the MPS real-versus-complex FFT rounding path")
    image = reference_apodization(image_for((32, 64), device), apodization)
    expected, _ = fully_padded_spectrum(image, 1.0, "replicate", 0.0, True)
    actual, _ = prepare_spectrum(image, 1.0, mode="replicate", fft_size="power2")
    assert actual.shape == (128, 256)
    # Real first-axis FFTs may round differently from the complete fft2 path
    # on MPS. Matching its complex input path also protects close projection
    # minima from changes caused solely by preparation roundoff.
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("mode,value", PADDING_CASES)
def test_staged_preparation_preserves_input_gradients(device, mode, value):
    image = image_for((7, 11), device)
    actual_image = image.clone().requires_grad_()
    expected_image = image.clone().requires_grad_()
    expected, _ = fully_padded_spectrum(expected_image, 0.25, mode, value, True)
    actual, _ = prepare_spectrum(
        actual_image,
        0.25,
        mode=mode,
        constant_value=value,
        fft_size="power2",
    )
    weights = torch.linspace(
        0.2, 1.3, actual.numel(), dtype=torch.float32, device=device
    ).reshape(actual.shape)

    def loss(spectrum):
        return (
            (spectrum.real.square() + 0.75 * spectrum.imag.square()) * weights
        ).mean()

    (actual_gradient,) = torch.autograd.grad(loss(actual), actual_image)
    (expected_gradient,) = torch.autograd.grad(loss(expected), expected_image)
    assert bool(torch.isfinite(actual_gradient).all())
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode,value", PADDING_CASES)
@pytest.mark.parametrize("apodization", [None, "hann"])
def test_staged_hologram_matches_frozen_preparation_and_full_inverse(
    device, mode, value, apodization
):
    image = image_for((7, 11), device)
    background = torch.linspace(
        0.75, 1.5, image.numel(), dtype=torch.float32, device=device
    ).reshape(image.shape)
    wavelength, pixel_pitch = 532e-9, 1.07e-6
    normalized = reference_normalization(image, background)
    windowed = reference_apodization(normalized, apodization)
    # Use independent dimensional double-precision propagation as the reference;
    # the old float32 carrier introduced avoidable phase-rounding errors.
    spectrum, region = fully_padded_spectrum(
        windowed.cpu().double(), 0.25, mode, value, True
    )
    fy = torch.fft.fftfreq(spectrum.shape[0], d=pixel_pitch, dtype=torch.float64)
    fx = torch.fft.fftfreq(spectrum.shape[1], d=pixel_pitch, dtype=torch.float64)
    kernel = (
        -2j
        * np.pi
        / wavelength
        * torch.sqrt(
            (1 - wavelength**2 * (fy[:, None] ** 2 + fx[None, :] ** 2)).to(
                torch.complex128
            )
        )
    )
    depths = torch.tensor([-0.005, 0.0, 0.015], dtype=torch.float64)
    full_field = torch.fft.ifft2(
        spectrum.unsqueeze(0) * torch.exp(kernel.unsqueeze(0) * depths[:, None, None])
    ).abs()
    expected = full_field[..., region.top : region.bottom, region.left : region.right]
    hologram = Hologram(
        image,
        wavelength=wavelength,
        pixel_pitch=pixel_pitch,
        background=background,
        padding_factor=0.25,
        fft_size="power2",
        apodization=apodization,
        padding_mode=mode,
        padding_value=value,
        device=device,
    )
    assert hologram.padded_shape == tuple(spectrum.shape)
    assert region_tuple(hologram.core.crop_region) == region_tuple(region)
    actual = hologram.refocus(depths).cpu().double()
    # Pointwise amplitude accuracy, normalized by prepared input/exterior scale.
    scale = max(float(windowed.abs().max()), abs(value), 1e-8)
    assert float((actual - expected).abs().max()) / scale < 1e-3
