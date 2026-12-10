"""Image-preparation utilities for hologram refocusing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class CropRegion:
    """Record the slice that maps a padded image back to the original field of view."""

    top: int
    bottom: int
    left: int
    right: int

    @property
    def height(self) -> int:
        """Return the cropped height."""
        return self.bottom - self.top

    @property
    def width(self) -> int:
        """Return the cropped width."""
        return self.right - self.left


def next_power_of_two(value: int) -> int:
    """Return the smallest power of two that is greater than or equal to ``value``."""
    if value < 1:
        return 1
    return 2 ** int(math.ceil(math.log2(value)))


def normalize_hologram(
    image: torch.Tensor,
    background: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize an input hologram by an optional background frame.

    The original implementation divided the raw image by the background and then
    clamped negative values to zero. This helper keeps that exact behavior while
    moving the validation and normalization details out of the main class.
    """

    if image.ndim != 2:
        raise ValueError("image must be a 2D tensor")

    image = image.float()

    if background is None:
        background = torch.ones((1, 1), dtype=image.dtype, device=image.device)
    else:
        background = background.float()

    if background.shape not in {image.shape, (1, 1)}:
        raise ValueError("background must have shape (1, 1) or match image")

    epsilon = torch.finfo(image.dtype).eps
    normalized = image / torch.clamp(background, min=epsilon)
    return torch.clamp(normalized, min=0.0)


def build_hann_window(
    shape: tuple[int, int], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Build a separable 2D Hann window for the provided shape."""

    height, width = shape
    window_y = torch.hann_window(height, periodic=False, device=device, dtype=dtype)
    window_x = torch.hann_window(width, periodic=False, device=device, dtype=dtype)
    return window_y[:, None] * window_x[None, :]


def apply_apodization(image: torch.Tensor, apodization: str | None) -> torch.Tensor:
    """Apply an optional edge-tapering window before propagation.

    ``None`` keeps the input untouched. ``"hann"`` multiplies the image by a
    2D Hann window, which reduces hard edges before padding and FFT-based
    propagation.
    """

    if apodization is None:
        return image

    apodization_name = apodization.lower()
    if apodization_name == "none":
        return image
    if apodization_name == "hann":
        window = build_hann_window(image.shape, device=image.device, dtype=image.dtype)
        return image * window

    raise ValueError(f"Unsupported apodization window: {apodization}")


def _pad_tensor(
    image: torch.Tensor,
    padding: tuple[int, int, int, int],
    mode: str,
    constant_value: float,
) -> torch.Tensor:
    """Pad a 2D tensor using a mode supported by ``torch.nn.functional.pad``."""

    image_4d = image.unsqueeze(0).unsqueeze(0)
    if mode == "constant":
        padded = F.pad(image_4d, padding, mode=mode, value=constant_value)
    else:
        padded = F.pad(image_4d, padding, mode=mode)
    return padded.squeeze(0).squeeze(0)


def pad_hologram(
    image: torch.Tensor,
    padding_factor: float,
    *,
    mode: str = "constant",
    constant_value: float = 0.0,
    use_next_power_of_two: bool = True,
) -> tuple[torch.Tensor, CropRegion]:
    """Pad a hologram and return both the padded image and crop metadata.

    The first pad grows the image symmetrically to create propagation margin.
    The optional second pad extends only the bottom and right edges so the FFT
    domain can use power-of-two dimensions without changing the crop origin.
    """

    if padding_factor < 0:
        raise ValueError("padding_factor must be non-negative")

    height, width = image.shape
    pad_top = int(padding_factor * height)
    pad_bottom = int(padding_factor * height)
    pad_left = int(padding_factor * width)
    pad_right = int(padding_factor * width)

    padded = _pad_tensor(
        image,
        (pad_left, pad_right, pad_top, pad_bottom),
        mode=mode,
        constant_value=constant_value,
    )

    if use_next_power_of_two:
        padded_height, padded_width = padded.shape
        target_height = next_power_of_two(padded_height)
        target_width = next_power_of_two(padded_width)
        extra_bottom = target_height - padded_height
        extra_right = target_width - padded_width
        padded = _pad_tensor(
            padded,
            (0, extra_right, 0, extra_bottom),
            mode=mode,
            constant_value=constant_value,
        )

    crop_region = CropRegion(
        top=pad_top,
        bottom=pad_top + height,
        left=pad_left,
        right=pad_left + width,
    )
    return padded, crop_region


def crop_to_region(image: torch.Tensor, crop_region: CropRegion) -> torch.Tensor:
    """Crop a 2D image or 3D depth stack back to the original field of view."""

    if image.ndim == 2:
        return image[
            crop_region.top : crop_region.bottom, crop_region.left : crop_region.right
        ]
    if image.ndim == 3:
        return image[
            :,
            crop_region.top : crop_region.bottom,
            crop_region.left : crop_region.right,
        ]
    raise ValueError("image must be 2D or 3D")
