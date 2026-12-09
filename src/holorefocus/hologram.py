"""Thin Python interface to the Rust CPU and portable GPU refocusing engines."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from ._arrays import is_torch, to_numpy, wrap
from ._rust import RefocusCore
from .preprocessing import CropRegion


class Hologram:
    """Prepare a hologram in Rust and refocus it on the CPU or GPU.

    NumPy input produces NumPy output. CPU PyTorch input produces CPU PyTorch
    output when PyTorch is installed. Preprocessing, FFTs, transfer functions,
    and minimum-amplitude projections execute in Rust. Diagnostic array
    properties return independent snapshots of the core's cached state.
    """

    def __init__(
        self,
        image: Any,
        wavelength: float,
        pixel_pitch: float,
        background: Any = None,
        depth: Any = 0.0,
        padding_factor: float = 1.0,
        use_next_power_of_two: bool = True,
        apodization: str | None = "hann",
        padding_mode: str = "replicate",
        padding_value: float = 0.0,
        device: Any = None,
        *,
        threads: int | None = None,
    ) -> None:
        self.device = self._select_device(device)
        self.threads = threads if threads is not None else (os.cpu_count() or 1)
        if not isinstance(self.threads, int) or self.threads < 1:
            raise ValueError("threads must be a positive integer")
        self._like = image
        if is_torch(image) and self.device == "cpu":
            self.device = image.device
        self.wavelength = wavelength
        self.pixel_pitch = pixel_pitch
        self.padding_factor = padding_factor
        self.apodization = apodization
        self.padding_mode = padding_mode
        self.padding_value = padding_value
        self._core = RefocusCore(
            image=to_numpy(image),
            background=None if background is None else to_numpy(background),
            wavelength=wavelength,
            pixel_pitch=pixel_pitch,
            padding_factor=padding_factor,
            use_next_power_of_two=use_next_power_of_two,
            apodization=apodization,
            padding_mode=padding_mode,
            padding_value=padding_value,
            threads=self.threads,
        )
        self.crop_region = CropRegion(*self._core.crop_region)
        if self.device == "gpu":
            self._core.enable_gpu()
        self.minimum_projection = None
        self.refocus(depth)

    @staticmethod
    def _select_device(device: Any) -> str:
        if str(device) == "gpu":
            return "gpu"
        if device is not None and str(device) not in {"cpu", "cpu:0"}:
            raise ValueError("select 'cpu' for CPU execution or 'gpu' for the portable GPU backend")
        return "cpu"

    def _coerce_depths(self, depth: Any) -> np.ndarray:
        if not np.isscalar(depth) and not isinstance(depth, np.ndarray) and not is_torch(depth):
            depth = list(depth)
        depths = to_numpy(depth).reshape(-1)
        if depths.size == 0:
            raise ValueError("depth input must contain at least one value")
        return depths

    @property
    def original_shape(self) -> tuple[int, int]:
        return tuple(self._core.original_shape)

    @property
    def padded_shape(self) -> tuple[int, int]:
        return tuple(self._core.padded_shape)

    @property
    def gpu_info(self) -> dict[str, str] | None:
        """Return the selected hardware adapter and graphics API, if enabled."""
        info = self._core.gpu_info
        if info is None:
            return None
        strategy = self._core.gpu_strategy
        return {
            "adapter_name": info[0], "backend": info[1],
            "fft_strategy": strategy[0], "crop_strategy": strategy[1],
        }

    @property
    def raw_hologram(self):
        return wrap(self._core.raw_hologram, self._like)

    @property
    def windowed_hologram(self):
        return wrap(self._core.windowed_hologram, self._like)

    @property
    def padded_hologram(self):
        return wrap(self._core.padded_hologram, self._like)

    @property
    def spectrum(self):
        return wrap(self._core.spectrum, self._like)

    @property
    def unit_kernel(self):
        return wrap(self._core.unit_kernel, self._like)

    def refocus(self, depth: Any):
        """Return host amplitude images, including GPU readback when enabled."""
        depths = self._coerce_depths(depth)
        self.current_depths = wrap(depths.copy(), self._like)
        result = self._core.refocus(depths.tolist())
        if depths.size == 1:
            result = result[0]
        self.refocused_hologram = wrap(result, self._like)
        return self.refocused_hologram

    def refocus_gpu(self, depth: Any):
        """Return an independent GPU-resident image for one depth.

        Call ``synchronize()`` to wait for completion without downloading it,
        or ``to_numpy()`` to wait and copy the image to host memory.
        """
        depths = self._coerce_depths(depth)
        if depths.size != 1:
            raise ValueError("refocus_gpu takes one depth; use refocus for a host stack")
        self.current_depths = wrap(depths.copy(), self._like)
        self.refocused_hologram = self._core.refocus_gpu(float(depths[0]))
        return self.refocused_hologram

    def profile_gpu(self, depth: Any) -> dict[str, float]:
        """Return diagnostic GPU stage durations in seconds using timestamps.

        Profiling uses separate timestamped passes and does not replace the
        synchronized public-call benchmark. Hardware timestamp support is
        required.
        """
        depths = self._coerce_depths(depth)
        if depths.size != 1:
            raise ValueError("profile_gpu takes one depth")
        return dict(self._core.profile_gpu(float(depths[0])))

    def minimum_amplitude_projection(
        self,
        min_depth: float,
        max_depth: float,
        *,
        steps: int = 1000,
        batch_size: int = 10,
    ) -> np.ndarray:
        """Return minimum amplitude and its depth as a NumPy ``(H, W, 2)`` array."""
        if steps < 1:
            raise ValueError("steps must be at least 1")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.minimum_projection = self._core.minimum_amplitude_projection(
            min_depth, max_depth, steps, batch_size
        )
        return self.minimum_projection
