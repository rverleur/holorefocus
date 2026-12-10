"""Host-only FFT policy and small CPU checks of selected-grid preparation."""

import inspect

import pytest
import torch
import torch.nn.functional as F

from holorefocus import DimensionlessHologram, Hologram, fft_sizes
from holorefocus.fft_sizes import choose_fft_shape
from holorefocus.preprocessing import prepare_spectrum


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("preferred", [(31, 60), (32, 60), (31, 64), (32, 64)])
def test_auto_can_select_each_axis_independently(monkeypatch, device, preferred):
    # Exercise selection, without freezing empirically calibrated cost weights.
    monkeypatch.setattr(
        fft_sizes,
        "_estimated_work",
        lambda original, shape, profile: 1 if shape == preferred else 1000,
    )
    assert (
        choose_fft_shape((21, 40), (31, 60), policy="auto", device_type=device)
        == preferred
    )


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda", "unprofiled"])
def test_explicit_overrides_and_unknown_backend(device):
    original, geometric = (11, 17), (15, 25)
    assert (
        choose_fft_shape(original, geometric, policy="exact", device_type=device)
        == geometric
    )
    assert choose_fft_shape(
        original, geometric, policy="power2", device_type=device
    ) == (16, 32)
    if device in ("cuda", "unprofiled"):
        assert (
            choose_fft_shape(original, geometric, policy="auto", device_type=device)
            == geometric
        )


@pytest.mark.parametrize("policy", ["auto", "exact", "power2"])
@pytest.mark.parametrize("device", ["cpu", "mps", "unprofiled"])
def test_selection_never_crops_requested_geometry(policy, device):
    for original, geometric in [
        ((1, 1), (1, 1)),
        ((7, 11), (9, 15)),
        ((343, 683), (513, 1025)),
        ((5000, 4000), (15000, 12000)),
    ]:
        chosen = choose_fft_shape(
            original, geometric, policy=policy, device_type=device
        )
        assert all(target >= requested for target, requested in zip(chosen, geometric))
        assert all(isinstance(value, int) for value in chosen)


@pytest.mark.parametrize("policy", [None, True, "fastest", "POWER2"])
def test_invalid_policy_is_rejected_at_selector_and_public_interfaces(policy):
    with pytest.raises(ValueError, match="policy|fft_size|FFT"):
        choose_fft_shape((3, 5), (3, 5), policy=policy, device_type="cpu")
    with pytest.raises(ValueError, match="policy|fft_size|FFT"):
        prepare_spectrum(torch.ones(3, 5), 0.0, fft_size=policy)
    for cls, optics in [
        (Hologram, dict(wavelength=0.5, pixel_pitch=1.0)),
        (DimensionlessHologram, dict(wavelength_per_pixel=0.5)),
    ]:
        with pytest.raises(ValueError, match="policy|fft_size|FFT"):
            cls(torch.ones(3, 5), fft_size=policy, device="cpu", **optics)


@pytest.mark.parametrize(
    "original,geometric",
    [
        ((0, 3), (2, 3)),
        ((2.5, 3), (3, 3)),
        ((True, 3), (3, 3)),
        ((2, 3, 4), (2, 3)),
        ((2, 3), (1, 3)),
        ((2, 3), (2, 2)),
        ((2, 3), (2, 3.5)),
        ((2, 3), (2, 3, 4)),
    ],
)
def test_invalid_geometry_is_rejected(original, geometric):
    with pytest.raises(ValueError):
        choose_fft_shape(original, geometric, policy="auto", device_type="cpu")


@pytest.mark.parametrize("shape", [(21, 40), (40, 21)])
@pytest.mark.parametrize(
    "mode,value",
    [("replicate", 0.0), ("reflect", 0.0), ("circular", 0.0), ("constant", 2.75)],
)
def test_auto_spectrum_matches_independent_two_stage_full_fft(shape, mode, value):
    # Distinct nonzero edges expose boundary changes from merging the two pads
    # or distributing final rounding cells to the top/left.
    image = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape) / 100
    original = image.clone()
    top, left = (int(length * 0.25) for length in shape)
    geometric = (shape[0] + 2 * top, shape[1] + 2 * left)
    target = choose_fft_shape(shape, geometric, policy="auto", device_type="cpu")
    options = {"mode": mode, **({"value": value} if mode == "constant" else {})}
    first = F.pad(image[None, None], (left, left, top, top), **options)
    padded = F.pad(
        first, (0, target[1] - geometric[1], 0, target[0] - geometric[0]), **options
    )[0, 0]
    expected = torch.fft.fft2(padded.to(torch.complex64))
    spectrum, crop = prepare_spectrum(
        image, 0.25, mode=mode, constant_value=value, fft_size="auto"
    )
    assert tuple(spectrum.shape) == target
    assert (crop.top, crop.bottom, crop.left, crop.right) == (
        top,
        top + shape[0],
        left,
        left + shape[1],
    )
    torch.testing.assert_close(spectrum, expected, rtol=2e-5, atol=2e-3)
    torch.testing.assert_close(image, original, rtol=0, atol=0)


@pytest.mark.parametrize("policy", ["auto", "exact", "power2"])
@pytest.mark.parametrize("interface", ["dimensional", "dimensionless"])
def test_public_policy_and_new_frame_keep_selected_grid(policy, interface):
    image = torch.linspace(0.1, 1.0, 21 * 40).reshape(21, 40)
    expected = choose_fft_shape((21, 40), (31, 60), policy=policy, device_type="cpu")
    cls, optics = (
        (Hologram, dict(wavelength=0.5, pixel_pitch=1.0))
        if interface == "dimensional"
        else (DimensionlessHologram, dict(wavelength_per_pixel=0.5))
    )
    engine = cls(
        image,
        padding_factor=0.25,
        fft_size=policy,
        device="cpu",
        fusion="eager",
        **optics,
    )
    frame = engine.new_frame(image * 0.5)
    assert engine.padded_shape == frame.padded_shape == expected
    original_core = engine.core if interface == "dimensional" else engine
    new_core = frame.core if interface == "dimensional" else frame
    assert new_core.unit_kernel is original_core.unit_kernel
    assert new_core.crop_region == original_core.crop_region
    assert new_core.spectrum is not original_core.spectrum
    torch.testing.assert_close(
        frame.refocus(0.1), engine.refocus(0.1) * 0.5, rtol=2e-5, atol=2e-6
    )


def test_all_current_signatures_default_to_auto_without_legacy_boolean():
    for function in (Hologram, DimensionlessHologram, prepare_spectrum):
        parameters = inspect.signature(function).parameters
        assert parameters["fft_size"].default == "auto"
        assert "use_next_power_of_two" not in parameters
