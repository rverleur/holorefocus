"""Compare full-resolution CPU results; configure and run from an IDE."""

from __future__ import annotations

from dataclasses import asdict
import gc
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_refocus import BenchmarkConfig, _reference_class
from holorefocus import Hologram


def validate(config: BenchmarkConfig, depths: tuple[float, ...], output: Path) -> dict:
    torch.set_num_threads(config.threads)
    torch.set_num_interop_threads(config.interop_threads)
    image = np.random.default_rng(config.seed).random(
        (config.height, config.width), dtype=np.float32
    )
    options = dict(
        wavelength=config.wavelength,
        pixel_pitch=config.pixel_pitch,
        device="cpu",
        padding_factor=config.padding_factor,
        use_next_power_of_two=config.use_next_power_of_two,
        apodization=config.apodization,
        padding_mode=config.padding_mode,
        padding_value=config.padding_value,
    )
    reference = _reference_class()(image=torch.from_numpy(image), **options)
    expected = []
    for depth in depths:
        expected.append(reference.refocus(depth).numpy().copy())
        print(f"Reference result collected at {depth:g} m", flush=True)
    del reference
    gc.collect()
    candidate = Hologram(image=image, threads=config.threads, **options)
    report = {
        "config": asdict(config),
        "padded_shape": list(candidate.padded_shape),
        "normalized_rmse_limit": 1e-4,
        "max_absolute_error_limit": 1e-3,
        "comparisons": [],
    }
    for depth, target in zip(depths, expected):
        actual = candidate.refocus(depth)
        difference = actual.astype(np.float64) - target
        rmse = float(np.sqrt(np.mean(difference * difference)))
        target_rms = float(np.sqrt(np.mean(target.astype(np.float64) ** 2)))
        comparison = {
            "depth_m": depth,
            "rmse": rmse,
            "normalized_rmse": rmse / max(target_rms, np.finfo(np.float32).tiny),
            "max_absolute_error": float(np.max(np.abs(difference))),
            "finite": bool(np.isfinite(actual).all()),
        }
        comparison["passed"] = (
            comparison["finite"]
            and comparison["normalized_rmse"] <= report["normalized_rmse_limit"]
            and comparison["max_absolute_error"] <= report["max_absolute_error_limit"]
        )
        report["comparisons"].append(comparison)
        print(comparison, flush=True)
    report["passed"] = all(row["passed"] for row in report["comparisons"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise AssertionError(f"Rust/reference numerical comparison failed; see {output}")
    return report


if __name__ == "__main__":
    config = BenchmarkConfig()
    depths = (0.005, 0.010, 0.015)
    output = Path(__file__).resolve().parent / "results" / "numerical_validation.json"
    validate(config, depths, output)
