"""Stateful hologram refocusing interface."""

from __future__ import annotations

from collections.abc import Iterable
import math
from numbers import Real

import numpy as np
import torch

from .analysis import compute_minimum_amplitude_projection
from .preprocessing import (
    apply_apodization,
    normalize_hologram,
    pad_hologram,
)
from .propagation import build_rayleigh_sommerfeld_kernel, refocus_stack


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


class Hologram:
    """Represent a hologram and cache the tensors required for refocusing.

    The class owns the normalized hologram, the padded FFT-domain spectrum, and
    the Rayleigh-Sommerfeld unit kernel. Utilities that are not truly stateful,
    such as padding or min-projection logic, live in dedicated helper modules.
    """

    def __init__(
        self,
        image: ImageInput,
        wavelength: float,
        pixel_pitch: float,
        background: ImageInput | None = None,
        depth: DepthInput = 0.0,
        padding_factor: float = 1.0,
        use_next_power_of_two: bool = True,
        apodization: str | None = "hann",
        padding_mode: str = "replicate",
        padding_value: float = 0.0,
        device: str | torch.device | None = None,
    ) -> None:
        self.wavelength = _finite_scalar(wavelength, "wavelength", positive=True)
        self.pixel_pitch = _finite_scalar(pixel_pitch, "pixel_pitch", positive=True)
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
        # Coerce only once, including when the caller supplies a generator.
        self.refocus(depth)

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
    def _select_device(device: str | torch.device | None) -> torch.device:
        """Choose an execution device, preferring explicit input first."""

        if device is not None and device not in ("auto", "gpu"):
            return torch.device(device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if device == "gpu":
            raise RuntimeError("No CUDA or MPS GPU is available; use device='cpu' or 'auto'")
        return torch.device("cpu")

    def _coerce_depths(self, depth: DepthInput) -> torch.Tensor:
        """Convert depth input to a 1D float tensor on the active device."""

        if isinstance(depth, Real):
            value = _finite_scalar(depth, "depth")
            if abs(value) > _FLOAT32_MAX:
                raise ValueError("depth must be finite in float32")
            # Validate ordinary scalar calls on the host, without introducing
            # a GPU-to-CPU synchronization on the performance-critical path.
            return torch.tensor([value], device=self.device, dtype=torch.float32)
        if torch.is_tensor(depth):
            if depth.is_complex():
                raise ValueError("depth must contain real numeric values")
            depths = depth.to(dtype=torch.float32).reshape(-1)
            if depths.numel() == 0:
                raise ValueError("depth input must contain at least one value")
            if not bool(torch.isfinite(depths).all()):
                raise ValueError("depth must be finite in float32")
            return depths.to(device=self.device)
        if not isinstance(depth, np.ndarray) and not np.isscalar(depth):
            try:
                depth = list(depth)
            except TypeError as error:
                raise ValueError("depth must be a scalar or an iterable of real numbers") from error
        array = _numpy_float32(depth, "depth").reshape(-1)
        if array.size == 0:
            raise ValueError("depth input must contain at least one value")
        if not np.isfinite(array).all():
            raise ValueError("depth must be finite in float32")
        return torch.from_numpy(array).to(device=self.device)

    @property
    def original_shape(self) -> tuple[int, int]:
        """Return the shape of the normalized, unpadded hologram."""

        return tuple(self.raw_hologram.shape)

    @property
    def padded_shape(self) -> tuple[int, int]:
        """Return the shape of the padded hologram used for FFT propagation."""

        return tuple(self.padded_hologram.shape)

    def refocus(self, depth: DepthInput, *, output: str = "tensor") -> torch.Tensor | np.ndarray:
        """Refocus at depths in metres, returning float32 amplitudes.

        One depth returns ``(H, W)``; multiple depths return ``(D, H, W)``.
        The default Tensor stays on ``self.device``. ``output="numpy"`` detaches
        and transfers the result to the host. Earlier results remain valid
        after later calls; a CPU NumPy result shares storage with the latest
        ``refocused_hologram`` Tensor.
        """

        if output not in ("tensor", "numpy"):
            raise ValueError("output must be 'tensor' or 'numpy'")

        self.current_depths = self._coerce_depths(depth)
        refocused_cropped = refocus_stack(
            self.spectrum, self.unit_kernel, self.current_depths,
            crop_region=self.crop_region,
        )

        if self.current_depths.numel() == 1:
            self.refocused_hologram = refocused_cropped[0]
        else:
            self.refocused_hologram = refocused_cropped

        if output == "numpy":
            return self.refocused_hologram.detach().cpu().numpy()
        return self.refocused_hologram

    def minimum_amplitude_projection(
        self,
        min_depth: float,
        max_depth: float,
        *,
        steps: int = 1000,
        batch_size: int = 10,
        output: str = "numpy",
    ) -> np.ndarray | torch.Tensor:
        """Return ``(H, W, 2)`` minimum amplitude and its depth in metres.

        Channel 0 contains amplitudes and channel 1 their depths. Equal minima
        retain the first depth. The default returns a host NumPy array;
        ``output="tensor"`` retains the result on the execution device.
        """

        min_depth = _finite_scalar(min_depth, "min_depth")
        max_depth = _finite_scalar(max_depth, "max_depth")
        if max(abs(min_depth), abs(max_depth)) > _FLOAT32_MAX:
            raise ValueError("projection depths must be finite in float32")

        self.minimum_projection = compute_minimum_amplitude_projection(
            self.spectrum,
            self.unit_kernel,
            self.crop_region,
            min_depth,
            max_depth,
            steps=steps,
            batch_size=batch_size,
            output=output,
        )
        return self.minimum_projection
