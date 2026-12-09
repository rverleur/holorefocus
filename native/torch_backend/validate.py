"""Small native LibTorch parity checks against the frozen Python reference.

Run CPU by default. Schedule GPU validation separately from performance work.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .ctypes_backend import Session


def validate(device="cpu"):
    import torch
    from benchmarks.benchmark_refocus import _reference_class

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    selected = torch.device("mps" if device == "gpu" else "cpu")
    reference_class = _reference_class()
    image = np.random.default_rng(2105).random((32, 48), dtype=np.float32) - np.float32(0.2)
    cases = [
        dict(first_axis=axis, contiguous_fft=contiguous, padding_mode=mode,
             padding_factor=0.25, apodization="hann")
        for axis in ("x", "y") for contiguous in (False, True)
        for mode in ("constant", "replicate", "reflect", "circular")
    ]
    cases.append(dict(first_axis="x", contiguous_fft=False, padding_mode="replicate",
                      padding_factor=1.0, apodization="none"))
    results = []
    for index, case in enumerate(cases):
        physical = {name: value for name, value in case.items() if name not in {"first_axis", "contiguous_fft"}}
        physical.update(wavelength=532e-9, pixel_pitch=1.07e-6, use_next_power_of_two=True, padding_value=0.125)
        reference = reference_class(torch.from_numpy(image.copy()), device=selected, **physical)
        native_input = np.asfortranarray(image) if index % 2 else image
        with Session(native_input, device=device, threads=1, interop_threads=1,
                     first_axis=case["first_axis"], contiguous_fft=case["contiguous_fft"], **physical) as native:
            assert native.padded_shape == tuple(reference.padded_shape)
            for depth in (-0.005, 0.0, 0.015):
                expected = reference.refocus(depth).detach().cpu().numpy()
                actual = native.refocus_host(depth, order="F" if index % 2 else "C")
                assert actual.dtype == np.float32 and actual.shape == image.shape
                assert np.isfinite(actual).all() and np.isfinite(expected).all()
                difference = actual.astype(np.float64) - expected.astype(np.float64)
                nrmse = float(np.linalg.norm(difference) / max(np.linalg.norm(expected.astype(np.float64)), 1e-30))
                maximum = float(np.max(np.abs(difference)))
                assert nrmse <= 1e-4 and maximum <= 1e-3, (case, depth, nrmse, maximum)
                results.append(dict(case=case, depth_m=depth, normalized_rmse=nrmse, max_absolute_error=maximum))
            if device == "gpu":
                native.refocus_resident(0.01)
            info = native.info()
        del reference
    report = dict(device=device, native=info, checks=len(results), passed=True, comparisons=results)
    output = Path(__file__).resolve().parent / "build" / f"validation_{device}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {len(results)} native LibTorch/{device} comparisons against frozen PyTorch; {output}", flush=True)
    return report


if __name__ == "__main__":
    device = "cpu"  # Change to "gpu" only outside other performance jobs.
    validate(device)
