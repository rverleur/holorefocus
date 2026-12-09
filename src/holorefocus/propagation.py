"""Diffraction helpers for Rayleigh-Sommerfeld hologram propagation."""

from __future__ import annotations

import math

import torch

from .preprocessing import CropRegion


def build_rayleigh_sommerfeld_kernel(
    shape: tuple[int, int],
    wavelength: float,
    pixel_pitch: float,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Precompute the unit propagation kernel used for all refocus depths.

    The returned tensor is the depth-independent part of the transfer function.
    Refocusing at a specific depth only needs ``exp(kernel * depth)``.
    """

    height, width = shape
    frequency_y = torch.fft.fftfreq(height, d=pixel_pitch, device=device, dtype=torch.float32)
    frequency_x = torch.fft.fftfreq(width, d=pixel_pitch, device=device, dtype=torch.float32)
    fy, fx = torch.meshgrid(frequency_y, frequency_x, indexing="ij")

    # The square root naturally becomes complex for evanescent components,
    # which lets the Fourier-domain propagation model handle them correctly.
    propagation_term = 1.0 - (wavelength * fx) ** 2 - (wavelength * fy) ** 2
    propagation_term = propagation_term.to(torch.complex64)
    return -1j * (2.0 * math.pi / wavelength) * torch.sqrt(propagation_term)


def refocus_stack(
    spectrum: torch.Tensor,
    unit_kernel: torch.Tensor,
    depths: torch.Tensor,
    *,
    crop_region: CropRegion | None = None,
) -> torch.Tensor:
    """Refocus depths, optionally computing only the requested spatial crop.

    Transform x first, retain the requested x coordinates, then transform y.
    Cropping an already transformed axis preserves every frequency and the
    original padded propagation domain. Without a crop, return the full plane.
    """

    if depths.ndim == 0:
        depths = depths.unsqueeze(0)

    depths = depths.to(device=spectrum.device, dtype=torch.float32).reshape(-1, 1, 1)

    # Each requested depth gets its own transfer function, but the cached
    # hologram spectrum is shared across the whole batch.
    propagated_spectrum = spectrum.unsqueeze(0) * torch.exp(unit_kernel.unsqueeze(0) * depths)

    if crop_region is None:
        return torch.abs(torch.fft.ifft2(propagated_spectrum))

    field = torch.fft.ifft(propagated_spectrum, dim=-1, norm="backward")
    field = field[..., crop_region.left:crop_region.right]
    field = torch.fft.ifft(field, dim=-2, norm="backward")
    field = field[..., crop_region.top:crop_region.bottom, :]
    return torch.abs(field)
