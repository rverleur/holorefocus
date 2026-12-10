"""Dimensionless hologram preparation and propagation; no length units enter here."""

from __future__ import annotations

import math
from collections.abc import Iterable
from copy import copy
from numbers import Integral, Real

import numpy as np
import torch

from .analysis import compute_minimum_amplitude_projection
from .preprocessing import (
    build_hann_window,
    normalize_hologram,
    prepare_spectrum,
)
from .propagation import build_rayleigh_sommerfeld_kernel, refocus_stack
from .propagation_product import can_use_pure_phase

ImageInput = np.ndarray | torch.Tensor
DepthInput = float | int | np.number | np.ndarray | Iterable[float] | torch.Tensor
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _finite_scalar(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (complex, np.complexfloating)) or (
        torch.is_tensor(value) and value.is_complex()
    ):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(result) or (positive and result <= 0.0):
        requirement = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {requirement}")
    return result


def _numpy_float32(value, name: str) -> np.ndarray:
    array = np.asarray(value)
    if np.iscomplexobj(array) or array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numeric values")
    with np.errstate(over="ignore", invalid="ignore"):
        array = array.astype(np.float32, copy=False)
    # PyTorch cannot wrap negative strides, and writable storage avoids its
    # warning about readonly NumPy buffers. Neither caller input is modified.
    if not array.flags.writeable or any(stride < 0 for stride in array.strides):
        array = array.copy()
    return array


class DimensionlessHologram:
    """Represent a hologram and cache the tensors required for refocusing.

    Construction prepares the spectrum and Rayleigh-Sommerfeld unit kernel.
    Distances are kz = 2*pi*z/wavelength; spatial frequencies are cycles/pixel.
    Refocusing and projection return amplitudes without retaining the results.
    """

    def __init__(
        self,
        image: ImageInput,
        *,
        wavelength_per_pixel: float,
        background: ImageInput | None = None,
        padding_factor: float = 1.0,
        fft_size: str = "auto",
        apodization: str | None = "hann",
        padding_mode: str = "replicate",
        padding_value: float = 0.0,
        device: str | torch.device = "auto",
        fusion: str = "auto",
    ) -> None:
        if fusion not in ("auto", "eager", "compiled"):
            raise ValueError("fusion must be 'auto', 'eager', or 'compiled'")
        self.fusion = fusion
        self.wavelength_per_pixel = _finite_scalar(
            wavelength_per_pixel, "wavelength_per_pixel", positive=True
        )
        self.padding_factor = _finite_scalar(padding_factor, "padding_factor")
        if self.padding_factor < 0:
            raise ValueError("padding_factor must be non-negative")
        self.padding_value = _finite_scalar(padding_value, "padding_value")
        self.device = self._select_device(device)
        self.apodization = apodization
        self.padding_mode = padding_mode
        image = self._coerce_image(image, "image")
        # Pin the actual device index so later CUDA default-device changes
        # cannot move newly created depth tensors away from this engine.
        self.device = image.device
        if background is not None:
            background = self._coerce_image(background, "background")

        self._original_shape = tuple(image.shape)
        self._background = background.clone() if background is not None else None
        self._window = (
            build_hann_window(self.original_shape, self.device, torch.float32)
            if apodization == "hann"
            else None
        )
        if apodization not in (None, "hann"):
            raise ValueError(f"Unsupported apodization window: {apodization}")
        if fft_size not in ("auto", "exact", "power2"):
            raise ValueError("fft_size must be 'auto', 'exact', or 'power2'")
        self.fft_size = fft_size
        self._prepare_frame(image)
        self._pure_phase = can_use_pure_phase(
            self.padded_shape, self.wavelength_per_pixel
        )
        self.unit_kernel = build_rayleigh_sommerfeld_kernel(
            self.spectrum.shape,
            wavelength_per_pixel=self.wavelength_per_pixel,
            device=self.device,
        )

    def _prepare_frame(self, image: torch.Tensor) -> None:
        prepared = normalize_hologram(image, self._background)
        if self._window is not None:
            prepared = prepared * self._window
        self._prepared_image = prepared
        self.spectrum, self.crop_region = prepare_spectrum(
            prepared,
            self.padding_factor,
            mode=self.padding_mode,
            constant_value=self.padding_value,
            fft_size=self.fft_size,
        )

    def new_frame(self, image: ImageInput) -> DimensionlessHologram:
        """Prepare a new frame, explicitly reusing this frame's optical setup.

        Shape, device, background, window, padding and propagation coefficients
        are unchanged. The new image and spectrum are independent of this frame.
        """
        image = self._coerce_image(image, "image")
        if tuple(image.shape) != self.original_shape:
            raise ValueError("new frame image must match the prepared image shape")
        frame = copy(self)
        frame._prepare_frame(image)
        return frame

    def _coerce_image(self, value: ImageInput, name: str) -> torch.Tensor:
        if torch.is_tensor(value):
            if value.is_complex():
                raise ValueError(f"{name} must contain real numeric values")
            if value.ndim != 2 or value.numel() == 0:
                raise ValueError(f"{name} must be a nonempty 2D array or tensor")
            # MPS cannot receive float64 tensors. Cast on the source device
            # first, retaining autograd for Tensor callers.
            return value.to(dtype=torch.float32).to(device=self.device)
        array = _numpy_float32(value, name)
        if array.ndim != 2 or array.size == 0:
            raise ValueError(f"{name} must be a nonempty 2D array or tensor")
        return torch.from_numpy(array).to(device=self.device)

    @staticmethod
    def _select_device(device: str | torch.device) -> torch.device:
        """Choose an execution device, preferring explicit input first."""

        if device not in ("auto", "gpu"):
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if device == "gpu":
            raise RuntimeError(
                "No CUDA or MPS GPU is available; use device='cpu' or 'auto'"
            )
        return torch.device("cpu")

    def _coerce_depths(self, depth: DepthInput) -> tuple[torch.Tensor, bool]:
        """Return prepared 1-D depths and whether the input was a scalar."""

        if isinstance(depth, Real):
            value = _finite_scalar(depth, "depth")
            if abs(value) > _FLOAT32_MAX:
                raise ValueError("depth must be finite in float32")
            # Validate ordinary scalar calls on the host, without introducing
            # a GPU-to-CPU synchronization on the performance-critical path.
            return torch.tensor([value], device=self.device, dtype=torch.float32), True
        if torch.is_tensor(depth):
            if depth.is_complex():
                raise ValueError("depth must contain real numeric values")
            if depth.ndim > 1:
                raise ValueError("depth must be a scalar or a one-dimensional sequence")
            depths = depth.to(dtype=torch.float32).reshape(-1)
            if depths.numel() == 0:
                raise ValueError("depth input must contain at least one value")
            if not bool(torch.isfinite(depths).all()):
                raise ValueError("depth must be finite in float32")
            return depths.to(device=self.device), depth.ndim == 0
        if not isinstance(depth, np.ndarray) and not np.isscalar(depth):
            try:
                depth = list(depth)
            except TypeError as error:
                raise ValueError(
                    "depth must be a scalar or an iterable of real numbers"
                ) from error
        array = _numpy_float32(depth, "depth")
        if array.ndim > 1:
            raise ValueError("depth must be a scalar or a one-dimensional sequence")
        if array.size == 0:
            raise ValueError("depth input must contain at least one value")
        if not np.isfinite(array).all():
            raise ValueError("depth must be finite in float32")
        return torch.from_numpy(array.reshape(-1)).to(
            device=self.device
        ), array.ndim == 0

    @property
    def original_shape(self) -> tuple[int, int]:
        """Return the shape of the normalized, unpadded hologram."""

        return self._original_shape

    @property
    def padded_shape(self) -> tuple[int, int]:
        """Return the shape of the padded hologram used for FFT propagation."""

        return tuple(self.spectrum.shape)

    def refocus(
        self, depth: DepthInput, *, output: str = "tensor"
    ) -> torch.Tensor | np.ndarray:
        """Refocus at dimensionless phase distances kz, returning float32 amplitudes.

        A scalar returns ``(H, W)``; a sequence returns ``(D, H, W)``, including
        a one-element sequence. Higher-dimensional depth arrays are rejected.
        The default Tensor stays on ``self.device``. ``output="numpy"`` detaches
        and transfers the result to the host. Results remain valid after later
        calls and are not retained by this object.
        """

        if output not in ("tensor", "numpy"):
            raise ValueError("output must be 'tensor' or 'numpy'")

        depths, scalar = self._coerce_depths(depth)
        refocused_cropped = refocus_stack(
            self.spectrum,
            self.unit_kernel,
            depths,
            crop_region=self.crop_region,
            method=self.fusion,
            pure_phase=self._pure_phase,
        )

        result = refocused_cropped[0] if scalar else refocused_cropped
        return result.detach().cpu().numpy() if output == "numpy" else result

    def minimum_amplitude_projection(
        self,
        min_depth: float,
        max_depth: float,
        *,
        steps: int,
        batch_size: int = 1,
        output: str = "tensor",
    ) -> np.ndarray | torch.Tensor:
        """Return ``(H, W, 2)`` minimum amplitude and its dimensionless phase distance kz.

        Channel 0 contains amplitudes and channel 1 their depths. Equal minima
        retain the first depth. The default Tensor stays on the execution
        device; ``output="numpy"`` detaches and returns a host array.
        """

        min_depth = _finite_scalar(min_depth, "min_depth")
        max_depth = _finite_scalar(max_depth, "max_depth")
        if max(abs(min_depth), abs(max_depth)) > _FLOAT32_MAX:
            raise ValueError("projection depths must be finite in float32")
        for name, value in (("steps", steps), ("batch_size", batch_size)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if output not in ("tensor", "numpy"):
            raise ValueError("output must be 'tensor' or 'numpy'")

        result = compute_minimum_amplitude_projection(
            self.spectrum,
            self.unit_kernel,
            self.crop_region,
            min_depth,
            max_depth,
            steps=steps,
            batch_size=batch_size,
            method=self.fusion,
            pure_phase=self._pure_phase,
        )
        return result.detach().cpu().numpy() if output == "numpy" else result
