"""Unit invariance, independent wave propagation, and explicit frame reuse."""

import math

import numpy as np
import pytest
import torch

from benchmarks.padding_reference.preprocessing import pad_hologram
from holorefocus import DimensionlessHologram, Hologram


def image(shape=(15, 23)):
    return np.random.default_rng(132).random(shape, dtype=np.float32)


@pytest.mark.parametrize("length_unit", [1.0, 1e3, 1e6, 1e9])
def test_dimensional_wrapper_is_invariant_to_length_unit(length_unit):
    options = dict(padding_factor=0.25, fft_size="exact", device="cpu")
    reference = Hologram(image(), wavelength=532e-9, pixel_pitch=1.07e-6, **options)
    scaled = Hologram(
        image(),
        wavelength=532e-9 * length_unit,
        pixel_pitch=1.07e-6 * length_unit,
        **options,
    )
    depths = np.array([-0.015, 0, 0.005])
    torch.testing.assert_close(
        scaled.refocus(depths * length_unit),
        reference.refocus(depths),
        rtol=1e-6,
        atol=1e-6,
    )


def test_wrapper_matches_explicit_dimensionless_engine():
    ratio = 532e-9 / 1.07e-6
    options = dict(padding_factor=0.25, device="cpu")
    core = DimensionlessHologram(image(), wavelength_per_pixel=ratio, **options)
    wrapper = Hologram(image(), wavelength=532e-9, pixel_pitch=1.07e-6, **options)
    depths = np.array([0.0, -0.001, 0.015])
    torch.testing.assert_close(
        wrapper.refocus(depths),
        core.refocus(math.tau * depths / 532e-9),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize(
    "ratio,phase_distance",
    [(0.01, 1e7), (0.5, 1000), (1.3, -100), (3.0, -0.1), (3.0, 0.1)],
)
def test_dimensionless_amplitude_matches_independent_double_precision(
    ratio, phase_distance
):
    values = torch.from_numpy(image())
    core = DimensionlessHologram(
        values,
        wavelength_per_pixel=ratio,
        padding_factor=0.25,
        fft_size="exact",
        apodization=None,
        device="cpu",
    )
    padded, crop = pad_hologram(
        values.double(), 0.25, mode="replicate", use_next_power_of_two=False
    )
    fy = torch.fft.fftfreq(padded.shape[0], dtype=torch.float64)
    fx = torch.fft.fftfreq(padded.shape[1], dtype=torch.float64)
    axial = torch.sqrt(
        (1 - ratio**2 * (fy[:, None] ** 2 + fx[None, :] ** 2)).to(torch.complex128)
    )
    expected = torch.fft.ifft2(
        torch.fft.fft2(padded) * torch.exp(-1j * phase_distance * axial)
    ).abs()
    expected = expected[crop.top : crop.bottom, crop.left : crop.right]
    actual = core.refocus(phase_distance).double()
    error = float((actual - expected).abs().max() / values.abs().max())
    assert error < 1e-4, error


def test_new_frame_reuses_optical_arrays_but_owns_its_spectrum(monkeypatch):
    original = Hologram(
        image(),
        wavelength=532e-9,
        pixel_pitch=1.07e-6,
        background=np.full((15, 23), 2.0),
        padding_factor=0.25,
        device="cpu",
    )
    before = original.refocus(0.001).clone()

    def unexpected_optical_preparation(*args, **kwargs):
        raise AssertionError("A new frame must reuse the prepared optics")

    monkeypatch.setattr(
        "holorefocus.core.build_rayleigh_sommerfeld_kernel",
        unexpected_optical_preparation,
    )
    next_pixels = image() * 0.5
    new = original.new_frame(next_pixels)
    assert new.core.unit_kernel is original.core.unit_kernel
    assert new.core._window is original.core._window
    assert new.core._background is original.core._background
    assert new.core.spectrum is not original.core.spectrum
    next_pixels[:] = 9
    torch.testing.assert_close(new.refocus(0.001), before * 0.5, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(original.refocus(0.001), before, rtol=0, atol=0)
    with pytest.raises(ValueError, match="shape"):
        original.new_frame(np.ones((16, 23)))


def test_dimensionless_core_has_no_dimensional_optical_state():
    core = DimensionlessHologram(
        image(), wavelength_per_pixel=0.5, padding_factor=0, device="cpu"
    )
    assert not hasattr(core, "wavelength")
    assert not hasattr(core, "pixel_pitch")
    assert core.unit_kernel[0, 0] == 0
