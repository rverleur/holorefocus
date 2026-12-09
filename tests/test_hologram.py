import pytest

torch = pytest.importorskip("torch")

from holorefocus import Hologram


def test_background_normalization_is_applied_before_refocus():
    image = torch.full((8, 8), 2.0, dtype=torch.float32)
    background = torch.full((8, 8), 4.0, dtype=torch.float32)

    hologram = Hologram(
        image=image,
        background=background,
        wavelength=532e-9,
        pixel_pitch=1.07e-6,
        padding_factor=0.0,
        use_next_power_of_two=False,
        apodization=None,
        device="cpu",
    )

    expected = torch.full((8, 8), 0.5, device=hologram.device)
    assert torch.allclose(hologram.refocus(0.0), expected)


def test_refocus_returns_original_shape_for_single_depth():
    image = torch.rand((16, 12), dtype=torch.float32)
    hologram = Hologram(
        image=image,
        wavelength=532e-9,
        pixel_pitch=1.07e-6,
        padding_factor=0.25,
        use_next_power_of_two=False,
        device="cpu",
    )

    refocused = hologram.refocus(0.0)

    assert refocused.shape == image.shape


def test_refocus_returns_stack_for_multiple_depths():
    image = torch.rand((10, 14), dtype=torch.float32)
    hologram = Hologram(
        image=image,
        wavelength=532e-9,
        pixel_pitch=1.07e-6,
        padding_factor=0.25,
        use_next_power_of_two=False,
        device="cpu",
    )

    refocused = hologram.refocus([0.0, 0.001, 0.002])

    assert refocused.shape == (3, *image.shape)


def test_minimum_amplitude_projection_returns_value_and_depth_channels():
    image = torch.ones((8, 8), dtype=torch.float32)
    hologram = Hologram(
        image=image,
        wavelength=532e-9,
        pixel_pitch=1.07e-6,
        padding_factor=0.0,
        use_next_power_of_two=False,
        apodization=None,
        device="cpu",
    )

    projection = hologram.minimum_amplitude_projection(0.0, 0.0, steps=1, batch_size=1)

    assert isinstance(projection, torch.Tensor)
    assert projection.shape == (8, 8, 2)
    assert (projection[:, :, 1] == 0.0).all()
    assert (projection[:, :, 0] >= 0.0).all()
