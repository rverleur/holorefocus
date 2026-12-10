"""Analysis utilities that operate on cached hologram propagation data."""

from __future__ import annotations

import torch

from .preprocessing import CropRegion, crop_to_region
from .propagation import refocus_stack


def compute_minimum_amplitude_projection(
    spectrum: torch.Tensor,
    unit_kernel: torch.Tensor,
    crop_region: CropRegion,
    min_depth: float,
    max_depth: float,
    *,
    steps: int = 1000,
    batch_size: int = 10,
):
    """Compute the minimum-amplitude projection and matching depth map.

    The return value has shape ``(H, W, 2)``. Channel ``[..., 0]`` stores the
    minimum amplitude seen across the requested depth range and channel
    ``[..., 1]`` stores the depth where that minimum occurred.
    """

    if steps < 1:
        raise ValueError("steps must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    device = spectrum.device
    depths = torch.linspace(
        min_depth, max_depth, steps, device=device, dtype=torch.float32
    )

    min_values = torch.full(
        (crop_region.height, crop_region.width),
        float("inf"),
        device=device,
        dtype=torch.float32,
    )
    min_depths = torch.zeros(
        (crop_region.height, crop_region.width),
        device=device,
        dtype=torch.float32,
    )

    for depth_batch in depths.split(batch_size):
        refocused_batch = refocus_stack(spectrum, unit_kernel, depth_batch)
        cropped_batch = crop_to_region(refocused_batch, crop_region)

        # A vectorized per-batch minimum keeps the logic clearer and avoids the
        # nested Python loop from the original script.
        batch_min_values, batch_argmin = torch.min(cropped_batch, dim=0)
        batch_min_depths = depth_batch[batch_argmin]

        update_mask = batch_min_values < min_values
        min_values = torch.where(update_mask, batch_min_values, min_values)
        min_depths = torch.where(update_mask, batch_min_depths, min_depths)

    return torch.stack((min_values, min_depths), dim=-1).detach().cpu().numpy()
