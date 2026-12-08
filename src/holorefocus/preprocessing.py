"""Image preparation delegated to the native CPU backend."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Any

import numpy as np

from . import _rust
from ._arrays import is_torch, require_cpu, to_numpy, wrap


@dataclass(frozen=True, slots=True)
class CropRegion:
    """Record the slice mapping a padded image to its original field of view."""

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
    """Return the smallest power of two greater than or equal to ``value``."""

    return 1 if value < 1 else 1 << (int(value) - 1).bit_length()


def normalize_hologram(image: Any, background: Any = None) -> Any:
    """Normalize by an optional background and clamp negative values in Rust."""

    image_array = to_numpy(image)
    if image_array.ndim != 2:
        raise ValueError("image must be a 2D array")
    background_array = None if background is None else to_numpy(background)
    if background_array is not None and background_array.shape not in {
        image_array.shape,
        (1, 1),
    }:
        raise ValueError("background must have shape (1, 1) or match image")
    return wrap(_rust.normalize_hologram(image_array, background_array), image)


def build_hann_window(
    shape: tuple[int, int],
    device: Any = None,
    dtype: Any = np.float32,
) -> Any:
    """Build a separable 2D Hann window in Rust, optionally as a CPU tensor."""

    require_cpu(device)
    height, width = shape
    window = _rust.build_hann_window(height, width)
    torch = sys.modules.get("torch")
    torch_dtype = getattr(torch, "dtype", None)
    torch_device = getattr(torch, "device", None)
    if torch_dtype is not None and isinstance(dtype, torch_dtype):
        return torch.from_numpy(window).to(dtype=dtype)
    window = window.astype(dtype, copy=False)
    if torch_device is not None and isinstance(device, torch_device):
        return torch.from_numpy(window)
    return window


def apply_apodization(image: Any, apodization: str | None) -> Any:
    """Apply an optional Hann taper in Rust before propagation."""

    mode = None if apodization is None else apodization.lower()
    if mode not in {None, "none", "hann"}:
        raise ValueError(f"Unsupported apodization window: {apodization}")
    return wrap(_rust.apply_apodization(to_numpy(image), mode), image)


def pad_hologram(
    image: Any,
    padding_factor: float,
    *,
    mode: str = "constant",
    constant_value: float = 0.0,
    use_next_power_of_two: bool = True,
) -> tuple[Any, CropRegion]:
    """Pad in Rust and return the slice restoring the original field of view."""

    if padding_factor < 0:
        raise ValueError("padding_factor must be non-negative")
    padded, crop = _rust.pad_hologram(
        to_numpy(image),
        padding_factor,
        mode,
        constant_value,
        use_next_power_of_two,
    )
    return wrap(padded, image), CropRegion(*crop)


def crop_to_region(image: Any, crop_region: CropRegion) -> Any:
    """Slice a 2D image or 3D depth stack to its original field of view."""

    if is_torch(image):
        require_cpu(image.device)
    if image.ndim not in {2, 3}:
        raise ValueError("image must be 2D or 3D")
    return image[
        ...,
        crop_region.top:crop_region.bottom,
        crop_region.left:crop_region.right,
    ]
