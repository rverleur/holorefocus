"""Projection analysis delegated to the native CPU backend."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _rust
from ._arrays import to_numpy
from .preprocessing import CropRegion


def compute_minimum_amplitude_projection(
    spectrum: Any,
    unit_kernel: Any,
    crop_region: CropRegion,
    min_depth: float,
    max_depth: float,
    *,
    steps: int = 1000,
    batch_size: int = 10,
    threads: int = 0,
) -> np.ndarray:
    """Return minimum amplitude and its depth as an ``(H, W, 2)`` array.

    Depth sampling, propagation, cropping, and minimum reduction run in Rust.
    The result remains a NumPy array for both NumPy and CPU tensor inputs.
    """

    if steps < 1:
        raise ValueError("steps must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    crop = (
        crop_region.top,
        crop_region.bottom,
        crop_region.left,
        crop_region.right,
    )
    return _rust.projection_from_spectrum(
        to_numpy(spectrum, np.complex64),
        to_numpy(unit_kernel, np.complex64),
        crop,
        min_depth,
        max_depth,
        steps,
        batch_size,
        threads,
    )
