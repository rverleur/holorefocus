"""Stateful Python entry point for MATLAB's supported ``py.`` interface."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json

import numpy as np

from .benchmark_refocus import BenchmarkConfig, _optimized_class, _version


class Session:
    """Prepare once; exchange only a depth and requested result per call."""

    def __init__(self, backend, image, config_json="{}"):
        image = np.array(image, dtype=np.float32, order="C", copy=True)
        if image.ndim != 2:
            raise ValueError("image must be two-dimensional")
        supplied = json.loads(str(config_json))
        supplied.pop("backend", None)
        # MATLAB adapter options describe the constructor, not trial counts.
        config = asdict(BenchmarkConfig())
        allowed = {
            "wavelength", "pixel_pitch", "padding_factor", "use_next_power_of_two",
            "apodization", "padding_mode", "padding_value", "threads", "interop_threads",
        }
        device = supplied.pop("device", "gpu")
        if device not in {"gpu", "cpu"}:
            raise ValueError("device must be gpu or cpu")
        unknown = supplied.keys() - allowed
        if unknown:
            raise ValueError(f"Unknown constructor options: {sorted(unknown)}")
        config.update(supplied)
        config["height"], config["width"] = image.shape
        self.backend = str(backend)
        options = {key: config[key] for key in allowed - {"threads", "interop_threads"}}
        options.update(image=image, depth=0.0)
        self.synchronize = lambda: None
        self.metadata = {
            "backend": self.backend,
            "input_sha256": hashlib.sha256(memoryview(image)).hexdigest(),
            "versions": {name: _version(name) for name in ("numpy", "torch", "holorefocus")},
        }
        if self.backend == "python_gpu_optimized":
            import torch

            torch.set_num_threads(int(config["threads"]))
            if torch.get_num_interop_threads() != int(config["interop_threads"]):
                torch.set_num_interop_threads(int(config["interop_threads"]))
            cls = _optimized_class()
            selected = cls._select_device(None if device == "gpu" else "cpu")
            if device == "gpu" and selected.type == "cpu":
                raise RuntimeError("No supported PyTorch GPU is available")
            if selected.type == "cuda":
                self.synchronize = lambda: torch.cuda.synchronize(selected)
            elif selected.type == "mps":
                self.synchronize = torch.mps.synchronize
            options.update(image=torch.from_numpy(image), device=selected)
            self.engine = cls(**options)
            self.metadata.update(device=str(selected), optimization=self.engine.optimization_info)
        elif self.backend == "rust_gpu":
            from holorefocus import Hologram

            self.engine = Hologram(**options, device=device, threads=int(config["threads"]))
            self.metadata.update(device=device, gpu_info=self.engine.gpu_info)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")
        self.synchronize()
        self.metadata.update(
            original_shape=list(self.engine.original_shape), padded_shape=list(self.engine.padded_shape)
        )
        self.output = None

    def refocus_host(self, depth):
        """Return an actual float32 NumPy image for MATLAB single conversion."""
        self.output = self.engine.refocus(float(depth))
        if self.backend == "python_gpu_optimized":
            self.output = self.output.detach().cpu().numpy()
        self.synchronize()
        return self.output

    def refocus_resident(self, depth):
        """Retain the output in the backend and wait for actual GPU completion."""
        if self.backend == "rust_gpu":
            self.output = self.engine.refocus_gpu(float(depth))
            self.output.synchronize()
        else:
            self.output = self.engine.refocus(float(depth))
            self.synchronize()

    def info_json(self):
        return json.dumps(self.metadata)

    def close(self):
        self.output = None
        self.engine = None
