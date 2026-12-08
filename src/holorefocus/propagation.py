"""Rayleigh-Sommerfeld propagation through the native CPU backend."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from . import _rust
from ._arrays import require_cpu, to_numpy, wrap


def build_rayleigh_sommerfeld_kernel(
    shape: tuple[int, int],
    wavelength: float,
    pixel_pitch: float,
    *,
    device: Any = None,
) -> Any:
    """Precompute the depth-independent complex propagation kernel in Rust."""

    require_cpu(device)
    height, width = shape
    kernel = _rust.build_rayleigh_sommerfeld_kernel(
        height, width, wavelength, pixel_pitch
    )
    torch = sys.modules.get("torch")
    torch_device = getattr(torch, "device", None)
    if torch_device is not None and isinstance(device, torch_device):
        return torch.from_numpy(kernel)
    return kernel


def refocus_stack(
    spectrum: Any,
    unit_kernel: Any,
    depths: Any,
    *,
    threads: int = 0,
) -> Any:
    """Refocus a cached spectrum at one or more depths entirely in Rust."""

    spectrum_array = to_numpy(spectrum, np.complex64)
    kernel_array = to_numpy(unit_kernel, np.complex64)
    depth_array = to_numpy(depths).reshape(-1)
    return wrap(
        _rust.refocus_stack(spectrum_array, kernel_array, depth_array, threads),
        spectrum,
    )
