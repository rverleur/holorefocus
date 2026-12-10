"""Propagation products with guarded, lazy pointwise compilation.

The caller supplies a dimensionless coefficient and phase distances. The eager
formula preserves evanescent signs and all gradient paths. Automatic fusion is
limited to the measured large-MPS, purely propagating case; all other devices
and smaller grids use eager execution unless compilation is requested explicitly.
"""

import math
import warnings
from dataclasses import dataclass, field
from itertools import count
from numbers import Integral
from threading import Lock, RLock
from types import FunctionType

import torch

_MIN_AUTO_BINS = 2048**2
_MAX_COMPILED_LAYOUTS = 32
_CACHE = {}
_CACHE_LOCK = RLock()
_CODE_IDS = count()
_AUTO_WARNING_EMITTED = False
_CAPACITY_FAILURE = None
_AUTO_DISABLED_DEVICES = {}


def can_use_pure_phase(shape, ratio):
    """Prove a float32-safe propagating band using host Nyquist bounds only."""
    if len(shape) != 2 or any(
        isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in shape
    ):
        raise ValueError("shape must contain two positive integer dimensions")
    try:
        ratio = float(ratio)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("ratio must be finite and positive") from error
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("ratio must be finite and positive")
    limits = torch.finfo(torch.float32)
    if ratio > limits.max:
        return False
    qy = ratio * ((shape[0] // 2) / shape[0])
    qx = ratio * ((shape[1] // 2) / shape[1])
    return qy * qy + qx * qx <= 1.0 - 16 * limits.eps


@dataclass
class _Entry:
    function: object = None
    ready: bool = False
    failure: str | None = None
    lock: object = field(default_factory=Lock)


def _tracks_gradients(values):
    if torch.is_grad_enabled() and any(value.requires_grad for value in values):
        return True
    # Forward AD remains enabled inside no_grad(), so it needs a separate check.
    return any(
        torch.autograd.forward_ad.unpack_dual(value).tangent is not None
        for value in values
    )


def effective_method(spectrum, coefficient, phases, method="auto", *, pure_phase=False):
    """Select eager/compiled before cache availability or compilation failures."""
    if method not in {"auto", "eager", "compiled"}:
        raise ValueError("method must be 'auto', 'eager', or 'compiled'")
    if not isinstance(pure_phase, bool):
        raise ValueError("pure_phase must be a bool")
    if method == "eager" or _tracks_gradients((spectrum, coefficient, phases)):
        return "eager"
    if method == "compiled":
        return "compiled"
    if str(spectrum.device) in _AUTO_DISABLED_DEVICES:
        return "eager"
    return (
        "compiled"
        if (
            spectrum.device.type == "mps"
            and spectrum.numel() >= _MIN_AUTO_BINS
            and pure_phase
        )
        else "eager"
    )


def _real_components(spectrum_parts, coefficient_parts, phases, pure_phase=False):
    phase = phases[:, None, None]
    angle = coefficient_parts[..., 1].unsqueeze(0) * phase
    if pure_phase:
        transfer_real = torch.cos(angle)
        transfer_imag = torch.sin(angle)
    else:
        magnitude = torch.exp(coefficient_parts[..., 0].unsqueeze(0) * phase)
        transfer_real = magnitude * torch.cos(angle)
        transfer_imag = magnitude * torch.sin(angle)
    real = spectrum_parts[..., 0].unsqueeze(0)
    imag = spectrum_parts[..., 1].unsqueeze(0)
    return (
        real * transfer_real - imag * transfer_imag,
        real * transfer_imag + imag * transfer_real,
    )


def _packed_product(spectrum_parts, coefficient_parts, phases, pure_phase=False):
    real, imag = _real_components(spectrum_parts, coefficient_parts, phases, pure_phase)
    output = torch.empty((*real.shape, 2), dtype=real.dtype, device=real.device)
    output[..., 0] = real
    output[..., 1] = imag
    return output


def _fresh_function():
    # Dynamo caches against code objects. A closure alone would share one code
    # object across every adaptive grid and exhaust its recompile limit. Give
    # each cached layout a distinct standard-Python code object instead.
    name = f"_packed_product_layout_{next(_CODE_IDS)}"
    code = _packed_product.__code__.replace(co_name=name)
    function = FunctionType(code, globals(), name, _packed_product.__defaults__)
    function.__qualname__ = name
    return function


def _layout_key(values, pure_phase):
    # Absolute storage offsets are runtime pointer information, not a layout:
    # projection batches slice one phase vector and must reuse the same graph.
    layouts = tuple(
        (
            str(value.device),
            tuple(value.shape),
            tuple(value.stride()),
            value.requires_grad,
            value.is_inference(),
        )
        for value in values
    )
    return (
        layouts,
        pure_phase,
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
        torch.are_deterministic_algorithms_enabled(),
        torch.get_num_threads(),
    )


def _entry_for(key):
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
        if len(_CACHE) >= _MAX_COMPILED_LAYOUTS:
            raise RuntimeError(
                f"Propagation compilation cache reached {_MAX_COMPILED_LAYOUTS} layouts; using a new process permits new layouts"
            )
        entry = _Entry()
        _CACHE[key] = entry
        return entry


def _invoke(entry, values, pure_phase):
    if entry.failure is not None:
        raise RuntimeError(entry.failure)
    if entry.ready:
        # Ordinary execution errors after successful compilation are not hidden.
        return entry.function(*values, pure_phase)
    with entry.lock:
        if entry.failure is not None:
            raise RuntimeError(entry.failure)
        if entry.ready:
            return entry.function(*values, pure_phase)
        try:
            entry.function = torch.compile(
                _fresh_function(), fullgraph=True, dynamic=False
            )
            result = entry.function(*values, pure_phase)
        except (MemoryError, torch.OutOfMemoryError):
            raise
        except Exception as error:
            entry.failure = f"{type(error).__name__}: {error}"
            entry.function = None
            raise
        entry.ready = True
        return result


def _warn_auto_failure(reason):
    global _AUTO_WARNING_EMITTED
    with _CACHE_LOCK:
        if _AUTO_WARNING_EMITTED:
            return
        _AUTO_WARNING_EMITTED = True
    warnings.warn(
        f"Automatic propagation fusion is unavailable; using eager PyTorch. {reason}",
        RuntimeWarning,
        stacklevel=3,
    )


def compilation_diagnostics():
    """Return compilation status/reasons without retaining tensors or outputs."""
    with _CACHE_LOCK:
        return {
            "cached_layouts": len(_CACHE),
            "capacity": _MAX_COMPILED_LAYOUTS,
            "ready_layouts": sum(entry.ready for entry in _CACHE.values()),
            "failures": [
                {"layout": repr(key), "reason": entry.failure}
                for key, entry in _CACHE.items()
                if entry.failure is not None
            ],
            "capacity_failure": _CAPACITY_FAILURE,
            "auto_disabled_devices": dict(_AUTO_DISABLED_DEVICES),
            "auto_warning_emitted": _AUTO_WARNING_EMITTED,
        }


def _eager(spectrum, coefficient, phases):
    return spectrum.unsqueeze(0) * torch.exp(
        coefficient.unsqueeze(0) * phases[:, None, None]
    )


def propagation_product(
    spectrum, coefficient, phases, *, method="auto", pure_phase=False
):
    """Return complex64 [D,H,W] S*exp(tau*K), preserving inputs and gradients.

    Inputs must share a device: complex64 spectrum/coefficient [H,W] and float32
    phases [D]. ``auto`` fuses only MPS grids with at least 2048**2 bins and
    ``pure_phase=True``. CPU/CUDA and reverse/forward AD use eager by default.
    ``compiled`` explicitly requests compilation on a supported backend, but
    still preserves gradients through eager execution. Explicit failures raise.

    The caller may set ``pure_phase=True`` ONLY after a host proof that K.real
    is zero; use can_use_pure_phase(shape, wavelength/pixel_pitch) for the
    actual grid bound with a float32 rounding margin.
    No GPU reduction or synchronization checks this promise. Finite input/phase
    validation belongs to the caller. Automatic compilation failures are cached,
    reported by compilation_diagnostics(), and warn once before eager fallback.
    At most 32 layouts/contexts are compiled per process; existing entries remain
    usable at capacity, while new automatic layouts fall back instead of churn.
    """
    global _CAPACITY_FAILURE
    if not all(
        isinstance(value, torch.Tensor) for value in (spectrum, coefficient, phases)
    ):
        raise TypeError("spectrum, coefficient, and phases must be tensors")
    if (
        spectrum.ndim != 2
        or min(spectrum.shape) == 0
        or coefficient.shape != spectrum.shape
    ):
        raise ValueError(
            "spectrum and coefficient must have matching nonempty 2D shapes"
        )
    if phases.ndim != 1 or phases.numel() == 0:
        raise ValueError("phases must be a nonempty 1D tensor")
    if (
        spectrum.dtype != torch.complex64
        or coefficient.dtype != torch.complex64
        or phases.dtype != torch.float32
    ):
        raise ValueError("spectrum/coefficient must be complex64 and phases float32")
    if spectrum.device != coefficient.device or spectrum.device != phases.device:
        raise ValueError("spectrum, coefficient, and phases must share a device")
    selected = effective_method(
        spectrum, coefficient, phases, method, pure_phase=pure_phase
    )
    if selected == "eager":
        return _eager(spectrum, coefficient, phases)
    values = (
        torch.view_as_real(spectrum.resolve_conj().resolve_neg()),
        torch.view_as_real(coefficient.resolve_conj().resolve_neg()),
        phases,
    )
    key = _layout_key(values, pure_phase)
    try:
        entry = _entry_for(key)
    except RuntimeError as error:
        if method == "compiled":
            raise
        _CAPACITY_FAILURE = str(error)
        _warn_auto_failure(str(error))
        return _eager(spectrum, coefficient, phases)
    try:
        return torch.view_as_complex(_invoke(entry, values, pure_phase))
    except (MemoryError, torch.OutOfMemoryError):
        raise
    except Exception:
        if method == "compiled" or entry.failure is None:
            raise
        with _CACHE_LOCK:
            _AUTO_DISABLED_DEVICES[str(spectrum.device)] = entry.failure
        _warn_auto_failure(entry.failure)
        return _eager(spectrum, coefficient, phases)
