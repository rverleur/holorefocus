"""Thin NumPy/ctypes binding to the optional native LibTorch C ABI.

This module does not import torch. The shared library uses LibTorch directly;
MATLAB and Python callers invoke the same native engine and FFT sequence.
"""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import sys

import numpy as np


class _Config(ct.Structure):
    _fields_ = [
        ("abi_version", ct.c_uint32), ("struct_size", ct.c_uint32),
        ("wavelength", ct.c_double), ("pixel_pitch", ct.c_double), ("padding_factor", ct.c_double),
        ("use_next_power_of_two", ct.c_uint32), ("apodization", ct.c_uint32), ("padding_mode", ct.c_uint32),
        ("padding_value", ct.c_float), ("threads", ct.c_uint32), ("device", ct.c_uint32),
        ("interop_threads", ct.c_uint32), ("first_axis", ct.c_uint32), ("contiguous_fft", ct.c_uint32),
    ]


class _Info(ct.Structure):
    _fields_ = [
        ("abi_version", ct.c_uint32), ("struct_size", ct.c_uint32),
        ("device", ct.c_uint32), ("threads", ct.c_uint32),
        ("height", ct.c_size_t), ("width", ct.c_size_t),
        ("padded_height", ct.c_size_t), ("padded_width", ct.c_size_t),
        ("backend", ct.c_char * 64), ("adapter", ct.c_char * 128),
        ("strategy", ct.c_char * 256), ("fft_strategy", ct.c_char * 128), ("crop_strategy", ct.c_char * 128),
    ]


_FLOAT_POINTER = ct.POINTER(ct.c_float)


def _load_library(path):
    if path is None:
        name = "libholorefocus_torch.dylib" if sys.platform == "darwin" else "libholorefocus_torch.so"
        path = Path(__file__).resolve().parent / "build" / name
    library = ct.CDLL(str(Path(path).resolve()))
    signatures = {
        "abi_version": ([], ct.c_uint32),
        "last_error": ([], ct.c_char_p),
        "config_default": ([ct.POINTER(_Config)], ct.c_int32),
        "create": ([_FLOAT_POINTER, ct.c_size_t, ct.c_size_t, ct.c_size_t, ct.c_uint32,
                    ct.POINTER(_Config), ct.POINTER(ct.c_void_p)], ct.c_int32),
        "info": ([ct.c_void_p, ct.POINTER(_Info)], ct.c_int32),
        "refocus": ([ct.c_void_p, ct.c_float, _FLOAT_POINTER, ct.c_size_t, ct.c_uint32], ct.c_int32),
        "refocus_resident_wait": ([ct.c_void_p, ct.c_float], ct.c_int32),
        "destroy": ([ct.c_void_p], ct.c_int32),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(library, "holorefocus_torch_" + name)
        function.argtypes, function.restype = arguments, result
    if library.holorefocus_torch_abi_version() != 1:
        raise RuntimeError("Native LibTorch ABI version mismatch")
    return library


class Session:
    """Prepare once; refocus into host arrays or retain completed GPU output."""

    def __init__(self, image, *, device="cpu", library=None, **options):
        if np.iscomplexobj(image):
            raise ValueError("image must be real")
        image = np.asarray(image, dtype=np.float32)
        if image.ndim != 2 or image.size == 0:
            raise ValueError("image must be a nonempty 2-D array")
        column_major = image.flags.f_contiguous and not image.flags.c_contiguous
        image = np.asfortranarray(image) if column_major else np.ascontiguousarray(image)
        self._library = _load_library(library)
        self._handle = ct.c_void_p()
        config = _Config()
        self._check(self._library.holorefocus_torch_config_default(ct.byref(config)))
        choices = {
            "device": {"cpu": 0, "gpu": 1, "mps": 1},
            "apodization": {None: 0, "none": 0, "hann": 1},
            "padding_mode": {"constant": 0, "replicate": 1, "reflect": 2, "circular": 3},
            "first_axis": {"x": 0, "y": 1},
        }
        allowed = {field for field, _ in _Config._fields_} - {"abi_version", "struct_size"}
        for name, value in dict(options, device=device).items():
            if name not in allowed:
                raise ValueError(f"Unknown native LibTorch option: {name}")
            if name in choices:
                try:
                    value = choices[name][value]
                except (KeyError, TypeError) as error:
                    raise ValueError(f"Invalid {name}: {value!r}") from error
            setattr(config, name, value)
        self._check(self._library.holorefocus_torch_create(
            image.ctypes.data_as(_FLOAT_POINTER), image.size, *image.shape, int(column_major),
            ct.byref(config), ct.byref(self._handle),
        ))
        metadata = self.info()
        self.original_shape = tuple(metadata["original_shape"])
        self.padded_shape = tuple(metadata["padded_shape"])

    def _check(self, status):
        if status:
            message = self._library.holorefocus_torch_last_error().decode("utf-8", errors="replace")
            raise RuntimeError(f"Native LibTorch status {status}: {message}")

    def _live(self):
        if not self._handle.value:
            raise RuntimeError("Native LibTorch session is closed")
        return self._handle

    def info(self):
        result = _Info(abi_version=1, struct_size=ct.sizeof(_Info))
        self._check(self._library.holorefocus_torch_info(self._live(), ct.byref(result)))
        metadata = {name: getattr(result, name).decode("utf-8") for name in (
            "backend", "adapter", "strategy", "fft_strategy", "crop_strategy",
        )}
        metadata.update(
            device="mps" if result.device else "cpu", threads=result.threads,
            original_shape=[result.height, result.width], padded_shape=[result.padded_height, result.padded_width],
        )
        return metadata

    def refocus_host(self, depth, *, order="C"):
        if order not in {"C", "F"}:
            raise ValueError("order must be C or F")
        output = np.empty(self.original_shape, dtype=np.float32, order=order)
        self._check(self._library.holorefocus_torch_refocus(
            self._live(), float(depth), output.ctypes.data_as(_FLOAT_POINTER), output.size, int(order == "F"),
        ))
        return output

    def refocus_resident(self, depth):
        self._check(self._library.holorefocus_torch_refocus_resident_wait(self._live(), float(depth)))

    def close(self):
        if getattr(self, "_handle", None) is not None and self._handle.value:
            handle, self._handle = self._handle, ct.c_void_p()
            self._check(self._library.holorefocus_torch_destroy(handle))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
