"""Stateful hologram refocusing interface."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .analysis import compute_minimum_amplitude_projection
from .preprocessing import (
    apply_apodization,
    crop_to_region,
    normalize_hologram,
    pad_hologram,
)
from .propagation import build_rayleigh_sommerfeld_kernel, refocus_stack

DepthInput = float | int | Sequence[float] | torch.Tensor


class Hologram:
    """Represent a hologram and cache the tensors required for refocusing.

    The class owns the normalized hologram, the padded FFT-domain spectrum, and
    the Rayleigh-Sommerfeld unit kernel. Utilities that are not truly stateful,
    such as padding or min-projection logic, live in dedicated helper modules.
    """

    def __init__(
        self,
        image: torch.Tensor,
        wavelength: float,
        pixel_pitch: float,
        background: torch.Tensor | None = None,
        depth: DepthInput = 0.0,
        padding_factor: float = 1.0,
        use_next_power_of_two: bool = True,
        apodization: str | None = "hann",
        padding_mode: str = "replicate",
        padding_value: float = 0.0,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = self._select_device(device)
        self.wavelength = wavelength
        self.pixel_pitch = pixel_pitch
        self.padding_factor = padding_factor
        self.apodization = apodization
        self.padding_mode = padding_mode
        self.padding_value = padding_value

        image = image.to(self.device)
        if background is not None:
            background = background.to(self.device)

        # Keep the normalized image separate from the apodized image so the
        # preprocessing path is easy to inspect and debug.
        self.raw_hologram = normalize_hologram(image, background)
        self.windowed_hologram = apply_apodization(self.raw_hologram, self.apodization)

        self.padded_hologram, self.crop_region = pad_hologram(
            self.windowed_hologram,
            self.padding_factor,
            mode=self.padding_mode,
            constant_value=self.padding_value,
            use_next_power_of_two=use_next_power_of_two,
        )

        # Cache the Fourier-domain representation once so later refocus calls
        # only need a per-depth transfer function and inverse FFT.
        self.spectrum = torch.fft.fft2(self.padded_hologram)
        self.unit_kernel = build_rayleigh_sommerfeld_kernel(
            self.padded_hologram.shape,
            wavelength=self.wavelength,
            pixel_pitch=self.pixel_pitch,
            device=self.device,
        )

        self.refocused_hologram = self.raw_hologram
        self.minimum_projection = None
        self.current_depths = self._coerce_depths(depth)

        self.refocus(depth)

    @staticmethod
    def _select_device(device: str | torch.device | None) -> torch.device:
        """Choose an execution device, preferring explicit input first."""

        if device is not None:
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _coerce_depths(self, depth: DepthInput) -> torch.Tensor:
        """Convert depth input to a 1D float tensor on the active device."""

        if torch.is_tensor(depth):
            depths = depth.to(device=self.device, dtype=torch.float32).flatten()
        elif isinstance(depth, (float, int)):
            depths = torch.tensor(
                [float(depth)], device=self.device, dtype=torch.float32
            )
        else:
            depths = torch.tensor(list(depth), device=self.device, dtype=torch.float32)

        if depths.numel() == 0:
            raise ValueError("depth input must contain at least one value")

        return depths

    @property
    def original_shape(self) -> tuple[int, int]:
        """Return the shape of the normalized, unpadded hologram."""

        return tuple(self.raw_hologram.shape)

    @property
    def padded_shape(self) -> tuple[int, int]:
        """Return the shape of the padded hologram used for FFT propagation."""

        return tuple(self.padded_hologram.shape)

    def refocus(self, depth: DepthInput) -> torch.Tensor:
        """Refocus the hologram at one depth or a stack of depths."""

        self.current_depths = self._coerce_depths(depth)
        refocused_stack_tensor = refocus_stack(
            self.spectrum, self.unit_kernel, self.current_depths
        )
        refocused_cropped = crop_to_region(refocused_stack_tensor, self.crop_region)

        if self.current_depths.numel() == 1:
            self.refocused_hologram = refocused_cropped[0]
        else:
            self.refocused_hologram = refocused_cropped

        return self.refocused_hologram

    def minimum_amplitude_projection(
        self,
        min_depth: float,
        max_depth: float,
        *,
        steps: int = 1000,
        batch_size: int = 10,
    ):
        """Compute and store the minimum-amplitude projection across a depth range."""

        self.minimum_projection = compute_minimum_amplitude_projection(
            self.spectrum,
            self.unit_kernel,
            self.crop_region,
            min_depth,
            max_depth,
            steps=steps,
            batch_size=batch_size,
        )
        return self.minimum_projection
