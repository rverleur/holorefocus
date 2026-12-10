"""Numerical parity with the original complete padded inverse transform."""

import math
import os

import numpy as np
import pytest
import torch

from holorefocus import DimensionlessHologram, Hologram
from holorefocus.propagation import refocus_stack


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "cpu":
        return torch.device("cpu")
    if os.environ.get("HOLOREFOCUS_TEST_GPU") != "1":
        pytest.skip("Set HOLOREFOCUS_TEST_GPU=1 for hardware parity checks")
    selected = DimensionlessHologram._select_device("auto")
    if selected.type == "cpu":
        pytest.fail("A supported GPU is required for this run")
    return selected


def make_hologram(device, shape=(11, 17), **options):
    defaults = dict(wavelength=532e-9, pixel_pitch=1.07e-6, padding_factor=0.25)
    defaults.update(options)
    image = torch.from_numpy(np.random.default_rng(840).random(shape, dtype=np.float32))
    return Hologram(image, device=device, **defaults)


def full_reference(hologram, depths):
    depths = torch.as_tensor(
        hologram._phase_distances(depths), dtype=torch.float32, device=hologram.device
    ).reshape(-1, 1, 1)
    field = torch.fft.ifft2(
        hologram.core.spectrum.unsqueeze(0)
        * torch.exp(hologram.core.unit_kernel.unsqueeze(0) * depths)
    ).abs()
    region = hologram.core.crop_region
    return field[..., region.top : region.bottom, region.left : region.right]


@pytest.mark.parametrize(
    "shape,padding,power_of_two",
    [
        ((7, 9), 0.25, True),
        ((11, 17), 0.5, True),
        ((12, 8), 0.0, False),
        ((9, 7), 0.25, False),
        ((1, 8), 0.0, False),
        ((8, 1), 0.0, False),
    ],
)
def test_pruned_inverse_preserves_full_transform(device, shape, padding, power_of_two):
    h = make_hologram(
        device,
        shape,
        padding_factor=padding,
        fft_size="power2" if power_of_two else "exact",
    )
    depths = [0.0, 0.005, -0.015]
    torch.testing.assert_close(
        h.refocus(depths), full_reference(h, depths), rtol=1e-4, atol=2e-6
    )
    torch.testing.assert_close(
        h.refocus(depths[1]), full_reference(h, depths[1])[0], rtol=1e-4, atol=2e-6
    )


@pytest.mark.parametrize(
    "padding_mode", ["constant", "replicate", "reflect", "circular"]
)
def test_pruning_preserves_padding_modes_and_background(device, padding_mode):
    h = make_hologram(
        device,
        padding_mode=padding_mode,
        padding_value=0.25,
        background=torch.full((11, 17), 2.0),
        apodization=None,
    )
    torch.testing.assert_close(
        h.refocus(0.007), full_reference(h, 0.007)[0], rtol=1e-4, atol=2e-6
    )


def test_pruning_preserves_signed_evanescent_propagation(device):
    h = make_hologram(
        device, (8, 16), pixel_pitch=100e-9, padding_factor=0, apodization=None
    )
    depths = [-2e-8, 0.0, 2e-8]
    torch.testing.assert_close(
        h.refocus(depths), full_reference(h, depths), rtol=1e-4, atol=2e-6
    )


@pytest.mark.parametrize("batch_size", [1, 3, 8])
def test_projection_matches_full_transform_and_depth_selection(device, batch_size):
    h = make_hologram(device, (7, 9))
    phases = torch.linspace(
        0.0, h._phase_distances(0.0078125), 5, device=device, dtype=torch.float32
    )
    field = torch.fft.ifft2(
        h.core.spectrum.unsqueeze(0)
        * torch.exp(h.core.unit_kernel.unsqueeze(0) * phases[:, None, None])
    ).abs()
    crop = h.core.crop_region
    amplitude, indices = field[..., crop.top : crop.bottom, crop.left : crop.right].min(
        dim=0
    )
    depths = (phases / math.tau) * h.wavelength
    actual = h.minimum_amplitude_projection(
        0.0, 0.0078125, steps=5, batch_size=batch_size
    )
    torch.testing.assert_close(actual[..., 0], amplitude, rtol=1e-4, atol=2e-6)
    torch.testing.assert_close(actual[..., 1], depths[indices], rtol=0, atol=0)


def test_prepared_stack_helper_requires_a_crop(device):
    h = make_hologram(device)
    depth = torch.tensor([0.005], dtype=torch.float32, device=device)
    with pytest.raises(TypeError):
        refocus_stack(h.core.spectrum, h.core.unit_kernel, h._phase_distances(depth))
    cropped = refocus_stack(
        h.core.spectrum,
        h.core.unit_kernel,
        h._phase_distances(depth),
        crop_region=h.core.crop_region,
    )
    assert cropped.shape == (1, *h.original_shape)
    torch.testing.assert_close(cropped, full_reference(h, depth), rtol=1e-4, atol=2e-6)


def test_global_default_dtype_does_not_change_single_precision_engine(device):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        h = make_hologram(device)
        assert h.core.spectrum.dtype == h.core.unit_kernel.dtype == torch.complex64
        assert h.refocus(0.005).dtype == torch.float32
    finally:
        torch.set_default_dtype(previous)
