"""Diffraction helpers for Rayleigh-Sommerfeld hologram propagation."""

from __future__ import annotations

import torch

from .preprocessing import CropRegion
from .propagation_product import propagation_product


def build_rayleigh_sommerfeld_kernel(
    shape: tuple[int, int],
    wavelength_per_pixel: float,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Return the dimensionless exponent coefficient for phase distance kz.

    Frequencies are cycles per pixel and q = wavelength/pixel_pitch * frequency.
    Remove the spatially uniform carrier phase, which cannot affect amplitude.
    Rationalizing sqrt(1-q^2)-1 avoids cancellation and improves float32 phase
    accuracy. Evanescent components retain the original signed propagation law.
    """

    height, width = shape
    qy = wavelength_per_pixel * torch.fft.fftfreq(
        height, device=device, dtype=torch.float32
    )
    qx = wavelength_per_pixel * torch.fft.fftfreq(
        width, device=device, dtype=torch.float32
    )
    radius_squared = qy[:, None].square() + qx[None, :].square()
    axial = torch.sqrt((1.0 - radius_squared).to(torch.complex64))
    return 1j * radius_squared / (1.0 + axial)


def refocus_stack(
    spectrum: torch.Tensor,
    unit_kernel: torch.Tensor,
    depths: torch.Tensor,
    *,
    crop_region: CropRegion,
    method: str = "auto",
    pure_phase: bool = False,
) -> torch.Tensor:
    """Refocus prepared 1-D float32 phase distances kz into the spatial crop.

    Transform x first, retain the requested x coordinates, then transform y.
    Cropping an already transformed axis preserves every frequency and the
    original padded propagation domain. Depths must be on the spectrum's device.
    """

    # Each requested depth gets its own transfer function, but the cached
    # hologram spectrum is shared across the whole batch.
    propagated_spectrum = propagation_product(
        spectrum,
        unit_kernel,
        depths,
        method=method,
        pure_phase=pure_phase,
    )

    field = torch.fft.ifft(propagated_spectrum, dim=-1, norm="backward")
    field = field[..., crop_region.left : crop_region.right]
    field = torch.fft.ifft(field, dim=-2, norm="backward")
    field = field[..., crop_region.top : crop_region.bottom, :]
    return torch.abs(field)
