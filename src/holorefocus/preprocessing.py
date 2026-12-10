"""Image-preparation utilities for hologram refocusing."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .fft_sizes import choose_fft_shape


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

    if apodization == "hann":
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


def prepare_spectrum(
    image: torch.Tensor,
    padding_factor: float,
    *,
    mode: str = "replicate",
    constant_value: float = 0.0,
    fft_size: str = "auto",
) -> tuple[torch.Tensor, CropRegion]:
    """Build the fully padded spectrum while delaying padding along y.

    Transform the original rows after padding x, extend those transformed rows
    using the exact y-padding map, then transform y. The final spectrum has the
    same padded frequency grid as padding both axes before a full 2-D FFT.
    Preserve geometric and power-of-two padding as separate stages, including
    their reflect/circular boundary behavior. Input is a prepared real float32
    2-D tensor.
    """

    if padding_factor < 0:
        raise ValueError("padding_factor must be non-negative")

    height, width = image.shape
    pad_top = int(padding_factor * height)
    pad_left = int(padding_factor * width)
    geometric_height = height + 2 * pad_top
    geometric_width = width + 2 * pad_left
    # Efficiency sizing runs last, after the complete requested geometric pad.
    target_height, target_width = choose_fft_shape(
        (height, width),
        (geometric_height, geometric_width),
        policy=fft_size,
        device_type=image.device.type,
    )
    extra_bottom = target_height - geometric_height
    extra_right = target_width - geometric_width

    # Integer row maps avoid complex padding kernels and reproduce both stages
    # without allocating a fully padded spatial image. Constant rows map to one
    # extra spatial row, transformed normally rather than guessed in frequency space.
    extend_rows = target_height != height
    row_indices = None
    if extend_rows:
        row_indices = torch.arange(height, device="cpu", dtype=torch.int64).reshape(
            1, 1, -1
        )
        padding_options = {"mode": mode}
        if mode == "constant":
            padding_options["value"] = height
            image = _pad_tensor(
                image, (0, 0, 0, 1), mode="constant", constant_value=constant_value
            )
        row_indices = F.pad(row_indices, (pad_top, pad_top), **padding_options)
        if extra_bottom:
            row_indices = F.pad(row_indices, (0, extra_bottom), **padding_options)

    padded_x = _pad_tensor(
        image,
        (pad_left, pad_left, 0, 0),
        mode=mode,
        constant_value=constant_value,
    )
    if extra_right:
        padded_x = _pad_tensor(
            padded_x,
            (0, extra_right, 0, 0),
            mode=mode,
            constant_value=constant_value,
        )
    # fft2 uses a complex transform on the real image. Match that arithmetic:
    # a real-input 1-D FFT can choose a different algorithm and rounding path.
    transformed_x = torch.fft.fft(padded_x.to(torch.complex64), dim=-1, norm="backward")
    if row_indices is not None:
        transformed_x = transformed_x.index_select(
            0, row_indices.reshape(-1).to(image.device)
        )
    spectrum = torch.fft.fft(transformed_x, dim=-2, norm="backward")

    crop_region = CropRegion(
        top=pad_top,
        bottom=pad_top + height,
        left=pad_left,
        right=pad_left + width,
    )
    return spectrum, crop_region
