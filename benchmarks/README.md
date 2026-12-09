# PyTorch and Rust CPU/GPU refocusing experiments

The current primary comparison is the original GPU-accelerated PyTorch implementation versus the portable Rust GPU implementation. Earlier CPU measurements are retained below. The original source is preserved under `python_reference/` so correctness and timing comparisons remain reproducible after the port.

## Measurement protocol

- Input: one deterministic, uniformly distributed float32 noise image with shape `(5000, 4000)`.
- Optical parameters: wavelength 532 nm; pixel pitch 1.07 µm.
- Existing defaults: Hann apodization, replicate padding, padding factor 1.0, and rounding to the next power of two. The resulting FFT domain is **16384 × 16384**, not 5000 × 4000.
- CPU backends use 12 compute threads. The PyTorch GPU backend uses the original automatic device selection (MPS on this machine). The measurement machine is an Apple M4 Max with 128 GiB RAM.
- Time construction separately, then discard three warmup calls and collect 30 single-depth refocus timings across deterministic depths from 5 to 15 mm.
- Time the public Python call, including result wrapping. Complete prior GPU work before timing and wait for each measured call to finish. Resident timings leave output on the GPU; host-ready timings include readback. Input generation and construction are outside the repeated-call timings. There is no caching of refocused outputs by depth.
- Run implementations in separate processes, without concurrent compilation or other benchmark processes.
- Preserve every timing sample, environment details, and descriptive statistics in JSON. Confidence intervals describe within-run variation, not performance across other machines.

`benchmark_refocus.py` keeps configuration in its `if __name__ == "__main__"` block for IDE use. The `python_reference` snapshot is benchmark-only code; it is not included in the installed package.

`validate_backends.py` compares the Rust and original CPU outputs at full resolution and three nonzero depths. It runs separately from timing so validation does not affect benchmark measurements.

## Portable GPU results — December 8, 2026

The Rust GPU backend uses wgpu 31 and original WGSL radix-4/2 FFT kernels. On this machine it selected **Apple M4 Max / Metal**. The implementation also targets Vulkan and DirectX 12, but those backends have not been tested on other hardware here. No vendor FFT library or PyTorch is used by the Rust GPU path.

These are four fresh, sequential processes with identical image hashes, optical parameters, padded FFT grids, and depth sequences. Each includes three warmups followed by 30 measured trials. Resident measurements wait for the corresponding GPU submission to complete; Rust returns an independently owned cropped GPU buffer. Host-ready measurements include GPU completion, readback, and a usable NumPy array for both implementations. Every previous trial completes before the next timed call starts.

| Output available at end of timing | PyTorch MPS mean (95% interval) | Rust wgpu Metal mean (95% interval) |
| --- | ---: | ---: |
| GPU-resident | **98.808 ms** (98.659–98.952) | **162.351 ms** (162.150–162.556) |
| Host NumPy array | **101.359 ms** (101.197–101.526) | **170.601 ms** (170.380–170.821) |

Rust GPU takes **1.64× as long as PyTorch GPU** for resident results and **1.68× as long** for host-ready results. Compared with the earlier 215.523 ms Rust CPU mean, resident GPU execution is **1.33× faster**, a **24.7% reduction in time**. GPU acceleration helps this Rust implementation, but it does not justify replacing the existing PyTorch GPU path on this machine.

All **134 tests pass** with native GPU hardware required. Full-resolution validation at 5, 10, and 15 mm agrees with PyTorch GPU to a maximum absolute amplitude error of **1.38×10⁻⁶** and normalized RMSE below **8×10⁻⁷**. Against Rust CPU, maximum absolute error is at most **2.99×10⁻⁷**. This validation runs independently from the timings and uses isolated backend processes.

The GPU path retains spectrum, coefficients, and FFT scratch buffers on device. Initialization currently prepares the image and forward FFT on CPU before upload. Projections use GPU refocusing followed by per-depth readback and CPU minimum reduction. Power-of-two padded dimensions are required, and the full complex-plane binding must fit the hardware's limit (2 GiB for this benchmark). Unsupported hardware produces an error instead of a software fallback.

The portable FFT currently makes separate global-memory passes for its stages. Fusing stages into workgroup memory is a candidate for a later optimization experiment; no such optimization or profiling is included in these results.

Raw results:

- [PyTorch GPU resident, fresh run](results/python_gpu_current.json)
- [Rust GPU resident](results/rust_gpu.json)
- [PyTorch GPU with NumPy readback](results/python_gpu_host.json)
- [Rust GPU with NumPy readback](results/rust_gpu_host.json)
- [GPU numerical validation](results/gpu_numerical_validation.json)

Select `backend = "rust_gpu"`, `"python_gpu"`, `"rust_gpu_host"`, or `"python_gpu_host"` in `benchmark_refocus.py` for these measurements. `validate_gpu.py` checks the full-resolution numerical comparison separately. Benchmark RSS is reported only on systems exposing the Unix `resource` module; it is `null` on Windows and is never a measure of GPU allocations.

## Initial CPU port results — December 8, 2026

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
