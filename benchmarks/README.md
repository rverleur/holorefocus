# PyTorch GPU versus Rust CPU refocusing experiment

The primary comparison is the original GPU-accelerated PyTorch implementation versus a Rust CPU implementation behind the Python `Hologram` interface. A PyTorch CPU baseline is also recorded. The original source is preserved under `python_reference/` so correctness and timing comparisons remain reproducible after the port.

## Measurement protocol

- Input: one deterministic, uniformly distributed float32 noise image with shape `(5000, 4000)`.
- Optical parameters: wavelength 532 nm; pixel pitch 1.07 µm.
- Existing defaults: Hann apodization, replicate padding, padding factor 1.0, and rounding to the next power of two. The resulting FFT domain is **16384 × 16384**, not 5000 × 4000.
- CPU backends use 12 compute threads. The PyTorch GPU backend uses the original automatic device selection (MPS on this machine). The measurement machine is an Apple M4 Max with 128 GiB RAM.
- Time construction separately, then discard three warmup calls and collect 30 single-depth refocus timings across deterministic depths from 5 to 15 mm.
- Time the public Python call, including result wrapping. Synchronize the GPU immediately before and after each timed call. GPU output remains on the GPU, matching the original API; a GPU-to-CPU copy is not included. Input generation and construction are outside the repeated-call timings. There is no caching of refocused outputs by depth.
- Run implementations in separate processes, without concurrent compilation or other benchmark processes.
- Preserve every timing sample, environment details, and descriptive statistics in JSON. Confidence intervals describe within-run variation, not performance across other machines.

`benchmark_refocus.py` keeps configuration in its `if __name__ == "__main__"` block for IDE use. The `python_reference` snapshot is benchmark-only code; it is not included in the installed package.

`validate_backends.py` compares the Rust and original CPU outputs at full resolution and three nonzero depths. It runs separately from timing so validation does not affect benchmark measurements.

## Results — December 8, 2026

Each row is 30 measured trials after three warmups, on the same seeded noise image and the same 16384 × 16384 padded grid. Python is 3.12.8, PyTorch is 2.15.0, and NumPy is 2.5.5. The Rust extension uses a release build with Rust 1.97.1, RustFFT, and Rayon; no machine-specific compiler flags were enabled.

| Implementation | Mean per refocus | Standard deviation | 95% interval for mean | Initialization (one observation) |
| --- | ---: | ---: | ---: | ---: |
| PyTorch, MPS GPU | **98.708 ms** | 0.421 ms | 98.565–98.861 ms | 0.797 s |
| Rust, 12 CPU threads | **215.523 ms** | 2.796 ms | 214.546–216.524 ms | 0.765 s |
| PyTorch, 12 CPU threads | **2574.660 ms** | 33.452 ms | 2563.034–2586.147 ms | 5.280 s |

Rust is **11.95× faster than PyTorch CPU**, but takes **2.18× as long as the existing PyTorch GPU path**. For this machine and workload, the experiment does not justify replacing the GPU path with Rust CPU. The Rust implementation remains on the experiment branch as a portable CPU option; it has not been merged into `main`.

The full-resolution Rust/CPU-reference comparison at 5, 10, and 15 mm passed: maximum absolute amplitude error was 2.98×10⁻⁷, with normalized RMSE at most 1.24×10⁻⁷. The functional suite also covers small odd/even shapes, all padding modes, projections, output ownership, and operation without PyTorch.

The confidence intervals use a seeded percentile bootstrap of the samples within each run. These serial measurements do not establish performance across other hardware or system conditions. Initialization includes preprocessing, the forward FFT, kernel creation, and the initial zero-depth refocus, but is only one observation per backend. GPU timing excludes copying output back to the CPU because the original API returns a GPU tensor. Reported process RSS does not account for GPU allocations and should not be compared across CPU and GPU runs.

Raw measurements and validation:

- [PyTorch GPU](results/python_gpu.json)
- [Rust CPU](results/rust_cpu.json)
- [PyTorch CPU](results/python_baseline.json)
- [Full-resolution numerical agreement](results/numerical_validation.json)

For IDE reruns, set `backend` in `benchmark_refocus.py` to `"python_gpu"`, `"rust"`, or `"python"` and run each in a fresh process. GPU benchmarks require access to the graphics device. The GPU path synchronizes both before and after each timing; removing those synchronizations would measure asynchronous dispatch rather than completed refocusing.
