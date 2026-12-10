"""Choose FFT dimensions after fixed geometric padding, using host integers only.

The offline CPU/MPS cost model ranks exact and next-power-of-two axis choices.
It neither selects geometric padding nor estimates propagation error. Additional
cells are placed by preprocessing, preserving its boundary-extension rules.
"""

from numbers import Integral

# Coarse ranking weights from M4 Max/PyTorch 2.15 workflow measurements.
# Score one constructed frame and one reused frame, each followed by refocusing.
# Include optical-kernel construction separately from the staged forward FFT.
# Unknown backends keep the exact requested extent; no runtime autotuning occurs.
_PROFILES: dict[str, dict[str, int]] = {
    "cpu": {
        "radix2": 10,
        "radix3": 8,
        "radix5": 8,
        "radix7": 8,
        "rough": 35,
        "grid": 100,
        "prepare_grid": 100,
        "input": 50,
        "output": 50,
        "overhead": 0,
        "kernel_grid": 250,
        "minimum_gain_percent": 5,
    },
    "mps": {
        "radix2": 1,
        "radix3": 1,
        "radix5": 8,
        "radix7": 8,
        "rough": 48,
        "grid": 150,
        "prepare_grid": 250,
        "input": 139,
        "output": 139,
        "overhead": 3_500_000_000,
        "kernel_grid": 250,
        "minimum_gain_percent": 5,
    },
}


def _factor_class(length):
    remaining = length
    largest = 2
    for factor in (2, 3, 5, 7):
        while remaining > 1 and remaining % factor == 0:
            remaining //= factor
            largest = factor
    return "rough" if remaining > 1 else f"radix{largest}"


def _fft_work(length, profile):
    # (length-1).bit_length() gives ceil(log2(length)) using integers only.
    return length * (length - 1).bit_length() * profile[_factor_class(length)]


def _estimated_work(original, shape, profile):
    height, width = shape
    rows, columns = original
    pixels = height * width
    forward = rows * _fft_work(width, profile) + width * _fft_work(height, profile)
    forward += profile["prepare_grid"] * pixels + profile["input"] * rows * columns
    # Transfer-function evaluation touches the whole grid, as does the first
    # inverse FFT. Spatial pruning reduces the second axis to original columns.
    refocus = height * _fft_work(width, profile) + columns * _fft_work(height, profile)
    refocus += profile["grid"] * pixels + profile["output"] * rows * columns
    kernel = profile["kernel_grid"] * pixels
    return profile["overhead"] + 2 * forward + kernel + 2 * refocus


def _shape(value, name):
    if len(value) != 2 or any(
        isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in value
    ):
        raise ValueError(f"{name} must contain two positive integers")
    return tuple(int(n) for n in value)


def choose_fft_shape(
    original_shape, geometric_shape, *, policy="auto", device_type="cpu"
):
    """Return an FFT shape at least as large as the requested geometric domain.

    ``exact`` leaves that domain unchanged; ``power2`` rounds both dimensions.
    ``auto`` evaluates all four axis combinations with a backend-specific cost
    model and rounds only for a predicted meaningful gain. These predictions
    are workload/hardware heuristics, not an accuracy rule or a speed guarantee.
    """
    if policy not in ("auto", "exact", "power2"):
        raise ValueError("fft_size must be 'auto', 'exact', or 'power2'")
    original = _shape(original_shape, "original_shape")
    exact = _shape(geometric_shape, "geometric_shape")
    if any(target < size for target, size in zip(exact, original)):
        raise ValueError("geometric_shape cannot be smaller than original_shape")
    rounded = tuple(1 << (n - 1).bit_length() for n in exact)
    if policy == "exact":
        return exact
    if policy == "power2":
        return rounded
    profile = _PROFILES.get(str(device_type).split(":", 1)[0])
    if profile is None:
        return exact
    choices = {exact, (exact[0], rounded[1]), (rounded[0], exact[1]), rounded}
    base_cost = _estimated_work(original, exact, profile)
    best_shape, best_cost = exact, base_cost
    for shape in choices:
        cost = _estimated_work(original, shape, profile)
        if (cost, shape[0] * shape[1], shape) < (
            best_cost,
            best_shape[0] * best_shape[1],
            best_shape,
        ):
            best_shape, best_cost = shape, cost
    if best_cost * 100 <= base_cost * (100 - profile["minimum_gain_percent"]):
        return best_shape
    return exact
