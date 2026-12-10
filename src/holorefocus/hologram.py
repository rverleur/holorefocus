"""Dimensional convenience API over the dimensionless propagation engine."""

from __future__ import annotations

import math
from copy import copy

import numpy as np
import torch

from .core import DepthInput, DimensionlessHologram, ImageInput, _finite_scalar


class Hologram:
    """Use wavelength, pixel pitch and depth in one shared length unit.

    Metres, micrometres or any other consistent length unit give the same result.
    Array calculations live in ``core`` and use only wavelength/pixel_pitch
    and phase distance kz = 2*pi*depth/wavelength.
    """

    def __init__(
        self,
        image: ImageInput,
        *,
        wavelength: float,
        pixel_pitch: float,
        background: ImageInput | None = None,
        padding_factor: float = 1.0,
        fft_size: str = "auto",
        apodization: str | None = "hann",
        padding_mode: str = "replicate",
        padding_value: float = 0.0,
        device: str | torch.device = "auto",
        fusion: str = "auto",
    ) -> None:
        self.wavelength = _finite_scalar(wavelength, "wavelength", positive=True)
        self.pixel_pitch = _finite_scalar(pixel_pitch, "pixel_pitch", positive=True)
        self.core = DimensionlessHologram(
            image,
            wavelength_per_pixel=self.wavelength / self.pixel_pitch,
            background=background,
            padding_factor=padding_factor,
            fft_size=fft_size,
            apodization=apodization,
            padding_mode=padding_mode,
            padding_value=padding_value,
            device=device,
            fusion=fusion,
        )

    @property
    def device(self) -> torch.device:
        """Device on which the dimensionless engine operates."""
        return self.core.device

    @property
    def original_shape(self) -> tuple[int, int]:
        """Image shape before padding."""
        return self.core.original_shape

    @property
    def padded_shape(self) -> tuple[int, int]:
        """Prepared FFT grid shape."""
        return self.core.padded_shape

    def _phase_distances(self, depth: DepthInput):
        if torch.is_tensor(depth):
            if depth.is_complex():
                raise ValueError("depth must contain real numeric values")
            return (depth / self.wavelength) * math.tau
        if not isinstance(depth, np.ndarray) and not np.isscalar(depth):
            try:
                depth = list(depth)
            except TypeError as error:
                raise ValueError(
                    "depth must be a scalar or an iterable of real numbers"
                ) from error
        if np.isscalar(depth):
            return (_finite_scalar(depth, "depth") / self.wavelength) * math.tau
        array = np.asarray(depth)
        if np.iscomplexobj(array) or array.dtype.kind not in "biuf":
            raise ValueError("depth must contain real numeric values")
        return (array.astype(np.float64) / self.wavelength) * math.tau

    def refocus(
        self, depth: DepthInput, *, output: str = "tensor"
    ) -> torch.Tensor | np.ndarray:
        """Return cropped amplitude at depths in the constructor's length unit."""
        return self.core.refocus(self._phase_distances(depth), output=output)

    def minimum_amplitude_projection(
        self,
        min_depth: float,
        max_depth: float,
        *,
        steps: int,
        batch_size: int = 1,
        output: str = "tensor",
    ) -> torch.Tensor | np.ndarray:
        """Return minimum amplitude and depth in the constructor's length unit."""
        if output not in ("tensor", "numpy"):
            raise ValueError("output must be 'tensor' or 'numpy'")
        result = self.core.minimum_amplitude_projection(
            (_finite_scalar(min_depth, "min_depth") / self.wavelength) * math.tau,
            (_finite_scalar(max_depth, "max_depth") / self.wavelength) * math.tau,
            steps=steps,
            batch_size=batch_size,
        )
        dimensional = torch.stack(
            (result[..., 0], (result[..., 1] / math.tau) * self.wavelength), dim=-1
        )
        return dimensional.detach().cpu().numpy() if output == "numpy" else dimensional

    def new_frame(self, image: ImageInput) -> Hologram:
        """Return an independent frame reusing the same optics and preprocessing."""
        frame = copy(self)
        frame.core = self.core.new_frame(image)
        return frame
