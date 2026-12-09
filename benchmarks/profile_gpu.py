"""Diagnostic GPU stage profiling; edit the configuration below in your IDE."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import statistics

import numpy as np

from holorefocus import Hologram

if __package__:
    from .benchmark_refocus import BenchmarkConfig, GPU_ENVIRONMENT_KEYS, _git_metadata
else:
    from benchmark_refocus import BenchmarkConfig, GPU_ENVIRONMENT_KEYS, _git_metadata


def profile(config, output_path, *, trials=5, depth=0.01):
    image = np.random.default_rng(config.seed).random(
        (config.height, config.width), dtype=np.float32
    )
    hologram = Hologram(
        image=image, wavelength=config.wavelength, pixel_pitch=config.pixel_pitch,
        padding_factor=config.padding_factor,
        use_next_power_of_two=config.use_next_power_of_two,
        apodization=config.apodization, padding_mode=config.padding_mode,
        padding_value=config.padding_value, device="gpu", threads=config.threads,
    )
    for _ in range(config.warmup_trials):
        hologram.refocus_gpu(depth).synchronize()
    samples = [hologram.profile_gpu(depth) for _ in range(trials)]
    stages = {name: statistics.mean(row[name] for row in samples) for name in samples[0]}
    report = {
        "config": asdict(config), "depth_m": depth, "trials": trials,
        "git": _git_metadata(), "gpu_info": hologram.gpu_info,
        "padded_shape": list(hologram.padded_shape),
        "strategy_environment": {
            key: os.environ.get(key) for key in GPU_ENVIRONMENT_KEYS
        },
        "method": "GPU timestamps in separate passes; diagnostic, not comparable to public-call wall timings",
        "samples_seconds": samples, "mean_stage_seconds": stages,
        "mean_sum_stage_seconds": sum(stages.values()),
        "unresolved_stage_names": [name for name, seconds in stages.items() if seconds <= 0],
        "timestamp_note": "A zero duration is unresolved by the timestamp counters, not evidence of zero work.",
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    for name, seconds in stages.items():
        print(f"{name}: {seconds * 1000:.3f} ms", flush=True)
    print(f"Stage total: {sum(stages.values()) * 1000:.3f} ms; saved {output_path}", flush=True)
    return report


if __name__ == "__main__":
    config = BenchmarkConfig()
    trials = 5
    depth = 0.01
    output = Path(__file__).resolve().parent / "results" / "gpu_profile_current.json"
    profile(config, output, trials=trials, depth=depth)
