"""Array conversion for the native CPU implementation.

PyTorch is optional and is never imported by this module. Already-loaded CPU
tensors can cross the native boundary through NumPy without a device transfer.
"""

from __future__ import annotations

import sys
from typing import Any

import numpy as np


def is_torch(value: Any) -> bool:
    """Return whether ``value`` is a tensor from an already-loaded PyTorch."""

    torch = sys.modules.get("torch")
    tensor_type = getattr(torch, "Tensor", None)
    return tensor_type is not None and isinstance(value, tensor_type)


def require_cpu(device: Any = None) -> None:
    """Reject a requested accelerator rather than silently transferring data."""

    if device is not None and str(device).split(":", 1)[0] != "cpu":
        raise ValueError("The Rust backend supports CPU arrays and tensors only")


def to_numpy(value: Any, dtype: Any = np.float32) -> np.ndarray:
    """Return a contiguous array with the requested native dtype."""

    if is_torch(value):
        require_cpu(value.device)
        torch = sys.modules["torch"]
        native_dtype = {
            np.dtype(np.float32): torch.float32,
            np.dtype(np.complex64): torch.complex64,
        }.get(np.dtype(dtype))
        value = value.detach().resolve_conj().resolve_neg()
        if native_dtype is not None:
            # Cast before NumPy conversion: bfloat16 and float8 have no NumPy
            # representation, but the original float32 pipeline accepts them.
            value = value.to(dtype=native_dtype)
        value = value.numpy()
    return np.ascontiguousarray(value, dtype=dtype)


def wrap(array: np.ndarray, like: Any) -> Any:
    """Return an array, or a CPU tensor when the original input was a tensor."""

    if is_torch(like):
        require_cpu(like.device)
        return sys.modules["torch"].from_numpy(array)
    return array
