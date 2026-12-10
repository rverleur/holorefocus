import pytest

torch = pytest.importorskip("torch")

from holorefocus.preprocessing import (
    apply_apodization,
    next_power_of_two,
    prepare_spectrum,
)


def test_next_power_of_two_handles_small_values():
    assert next_power_of_two(0) == 1
    assert next_power_of_two(1) == 1
    assert next_power_of_two(9) == 16


def test_hann_apodization_tapers_edges():
    image = torch.ones((8, 8), dtype=torch.float32)
    windowed = apply_apodization(image, "hann")

    assert torch.isclose(windowed[0, 0], torch.tensor(0.0))
    assert windowed[4, 4] > windowed[0, 4]


def test_apodization_has_one_explicit_disabled_setting():
    image = torch.ones((8, 8), dtype=torch.float32)
    assert torch.equal(apply_apodization(image, None), image)
    with pytest.raises(ValueError, match="apodization"):
        apply_apodization(image, "none")


def test_padding_returns_crop_that_restores_original_image():
    image = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    spectrum, crop_region = prepare_spectrum(
        image,
        padding_factor=0.5,
        mode="constant",
        constant_value=0.0,
        fft_size="exact",
    )

    padded = torch.fft.ifft2(spectrum).real
    restored = padded[
        crop_region.top : crop_region.bottom, crop_region.left : crop_region.right
    ]

    assert padded.shape == (8, 8)
    torch.testing.assert_close(restored, image, rtol=1e-6, atol=1e-6)
