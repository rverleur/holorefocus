# PyTorch and Rust CPU/GPU refocusing experiments

The current primary comparison includes the original GPU-accelerated PyTorch implementation, an optimized PyTorch variant, and the portable Rust GPU implementation. Earlier CPU measurements are retained below. The original source is preserved under `python_reference/` so correctness and timing comparisons remain reproducible after the port.

## Measurement protocol

- Input: one deterministic, uniformly distributed float32 noise image with shape `(5000, 4000)`.
- Optical parameters: wavelength 532 nm; pixel pitch 1.07 µm.
- Existing defaults: Hann apodization, replicate padding, padding factor 1.0, and rounding to the next power of two. The resulting FFT domain is **16384 × 16384**, not 5000 × 4000.
- CPU backends use 12 compute threads. The PyTorch GPU backend uses the original automatic device selection (MPS on this machine). The measurement machine is an Apple M4 Max with 128 GiB RAM.
- Time construction separately, then discard three warmup calls and collect 30 single-depth refocus timings across deterministic depths from 5 to 15 mm.
- Time the public Python call, including result wrapping. Complete prior GPU work before timing and wait for each measured call to finish. Resident timings leave output on the GPU; host-ready timings include readback. Input generation and construction are outside the repeated-call timings. There is no caching of refocused outputs by depth.
- Run implementations in separate processes, without concurrent compilation or other benchmark processes.
- Refocusing uses float32/complex64 for both implementations, including Rust's f32 GPU shaders. Some Rust setup constants and phase-table construction use float64, but neither timed FFT path uses double precision.
- Preserve every timing sample, environment details, and descriptive statistics in JSON. Confidence intervals describe within-run variation, not performance across other machines.

`benchmark_refocus.py` keeps configuration in its `if __name__ == "__main__"` block for IDE use. The `python_reference` snapshot is benchmark-only code; it is not included in the installed package.

`validate_backends.py` compares the Rust and original CPU outputs at full resolution and three nonzero depths. It runs separately from timing so validation does not affect benchmark measurements.

## MATLAB adapters — December 8, 2026

MATLAB **R2025b (25.2.0.2998904), native Apple silicon**, successfully runs both engines on the M4 Max GPU. The Python adapter uses the project's Python 3.12.8 environment in MATLAB's `InProcess` mode. A persistent session prepares each hologram once. The native Rust MEX calls the newly separated shared core through its C ABI, with **Python remaining NotLoaded** throughout both native benchmark cases.

These are ten fresh, sequential processes: four direct Python comparisons and six MATLAB cases. Each uses the exact same 5000×4000 seeded float32 image, 16384×16384 padded transform, optical parameters, and depth sequence, with three warmups and 30 measured calls. Input hashes are independently verified from MATLAB's actual matrix bytes. All work runs on GPU; host timings include a usable NumPy or MATLAB array, as applicable.

| Calling route | Completed GPU work, no host readback: mean (95% interval) | Host array available: mean (95% interval) |
| --- | ---: | ---: |
| Python → optimized PyTorch | 59.019 ms (58.902–59.133) | 59.461 ms (59.089–60.125), NumPy |
| Python → optimized Rust | 81.436 ms (81.312–81.587) | 88.352 ms (88.193–88.524), NumPy |
| MATLAB → Python → PyTorch | **59.617 ms** (59.119–60.325) | **64.569 ms** (63.405–66.774), MATLAB single |
| MATLAB → forwarding MEX → Python → PyTorch | **59.489 ms** (59.252–59.859) | **63.873 ms** (63.278–64.877), MATLAB single |
| MATLAB → native Rust MEX | 81.362 ms (81.274–81.457) | 89.386 ms (89.251–89.537), MATLAB single |

Calling optimized PyTorch from MATLAB adds about **5.1 ms** to the observed host-array mean versus direct Python, while retaining GPU acceleration. The forwarding MEX has a similar result: its interval overlaps the direct MATLAB/Python interval, so the 0.7 ms mean difference is not evidence of a speedup. The forwarding MEX simply calls the same MATLAB/Python adapter; it does not compile Python, remove the interpreter, or change the FFT kernels. For this workload, the supported direct Python interface is efficient and avoids that additional build step. MATLAB/PyTorch is still faster than native Rust MEX.

The no-readback column is a completion diagnostic, not an interchangeable MATLAB GPU-array API. Python retains its latest result; native MEX creates, waits for, and releases its temporary GPU output inside the call. Neither route delivers a MATLAB `gpuArray`. Use the host-array column to compare results directly usable in MATLAB. The wider Python host intervals retain all observed slow samples without exclusion; intervals describe within-run variation, not a guarantee across machines or sessions.

The shared Rust core's kernels are unchanged by the adapter work. `core.rs` holds the numerical engine, `python.rs` contains PyO3 conversion/bindings, and `ffi.rs` exposes a versioned C interface. Building with `--no-default-features` produces a standalone library: symbol/dependency inspection and a compiled C probe confirmed no Python, NumPy, or PyTorch dependency. MEX supplies MATLAB-owned column-major float32 buffers; Rust performs the required layout conversion. Retained C-ABI GPU outputs also survive engine destruction, verified independently with both readback layouts.

Validation passed for all six MATLAB cases at 5, 10, and 15 mm. Both Python routes were **bit-for-bit equal to the frozen PyTorch reference** at all three full-resolution outputs. Native Rust MEX had maximum absolute error **1.55×10⁻⁶** and normalized RMSE below **7.7×10⁻⁷**. All **189 Python tests**, **three standalone Rust C-ABI tests**, and MATLAB adapter checks passed. MATLAB checks cover shape/layout, single precision, signed and zero depths, output ownership, handle destruction, and error propagation.

Initialization is excluded from the repeated-call timings. Constructor fields are descriptive, not equivalent setup-only comparisons: the Python class performs a zero-depth refocus in its constructor, while native C-ABI creation only prepares/uploads state. No speed claim is made from those values. MATLAB launches use temporary preference directories, so the user's Python configuration is preserved.

Reproduce by building `build_mex()` and `build_python_mex()` from the repository's `matlab` directory, then configuring and running `benchmarks/benchmark_matlab.py` from an IDE. `matlab/test_adapters.m` runs the smaller integration checks. Configuration, per-trial timings, source/artifact hashes, input hashes, actual strategies, MATLAB/Python versions, and validation metrics are saved in JSON. All measured source corresponds to commit `2266f9f`; dirty-tree flags reflect generated reports and documentation.

Raw results:

- [Direct PyTorch no-readback](results/python_gpu_matlab_comparison.json), [direct PyTorch host](results/python_gpu_host_matlab_comparison.json)
- [Direct Rust no-readback](results/rust_gpu_matlab_comparison.json), [direct Rust host](results/rust_gpu_host_matlab_comparison.json)
- [MATLAB/Python no-readback](results/matlab_python_resident.json), [MATLAB/Python host](results/matlab_python_host.json)
- [MATLAB forwarding MEX no-readback](results/matlab_python_mex_resident.json), [MATLAB forwarding MEX host](results/matlab_python_mex_host.json)
- [MATLAB native Rust MEX no-readback](results/matlab_rust_mex_resident.json), [MATLAB native Rust MEX host](results/matlab_rust_mex_host.json)

MathWorks documents [Python 3.12 compatibility with R2025b](https://www.mathworks.com/support/requirements/python-compatibility.html), [in-process execution for performance](https://www.mathworks.com/help/matlab/ref/pyenv.html), and [numeric array conversion](https://www.mathworks.com/help/matlab/matlab_external/passing-data-to-python.html). The measurements here use R2025b's host-array bridge, not newer GPU-array interoperability features.

### Next performance experiments

- Make Rust choose its first FFT axis based on retained dimensions and measurements. The present Rust path performs 5000 second-axis transforms; PyTorch's selected x-first path performs 4000.
- Fuse propagation multiplication into the first Rust FFT load to remove a full-plane intermediate write/read, then retune workgroup sizes and register use using the stage profiler.
- Keep Rust projection minima/depths on GPU and download only the final projection. The PyTorch projection already reduces on GPU; native Rust currently reads back each depth.
- Reduce intermediate readback copies and output allocations, and share immutable plans/pipelines across prepared holograms. These primarily improve host-output and setup costs.
- Compare a mature native FFT backend. An optional LibTorch C++/Rust adapter could reuse the native PyTorch operations behind the same C ABI without Python, retaining a LibTorch dependency; it does not automatically make those kernels faster. [tch documents LibTorch integration](https://github.com/LaurentMazare/tch-rs/blob/main/README.md). [VkFFT documents Metal and Vulkan backends](https://github.com/DTolm/VkFFT/blob/master/documentation/VkFFT_API_guide.tex), but integrating native buffers and synchronization would be a separate experiment. Neither alternative has been implemented or benchmarked here.

## PyTorch spatial FFT pruning — December 8, 2026

The spatial pruning optimization also works with stock PyTorch. In these latest measurements, **optimized PyTorch is faster than optimized Rust**. Nine fresh, sequential processes used identical inputs, physical parameters, 16384 × 16384 FFT domains, and depth sequences. Each discarded three warmups and collected 30 synchronized measurements on Apple M4 Max / MPS or Metal. No result was cached by depth.

| Implementation | GPU-resident mean (95% interval) | Host NumPy mean (95% interval) |
| --- | ---: | ---: |
| Original PyTorch | 99.061 ms (98.906–99.223) | 101.031 ms (100.892–101.184) |
| Optimized PyTorch | **58.515 ms** (58.417–58.620) | **59.166 ms** (59.065–59.269) |
| Optimized Rust | 81.091 ms (80.903–81.283) | 88.244 ms (87.925–88.606) |

Optimized PyTorch reduces resident latency by **40.9%** versus the original and **27.8%** versus optimized Rust, corresponding to **1.69×** and **1.39×** throughput. With host readback, its throughput advantages are **1.71×** and **1.49×**. These results supersede the earlier conclusion that Rust leads the available PyTorch implementation. They establish a new baseline for the shared Rust core; they do not establish performance on other GPUs.

`python_optimized.py` subclasses the frozen reference and reuses its preparation, physical kernel, device selection, and depth coercion. It replaces the full inverse 2D FFT with two 1D inverse FFTs and crops each spatial dimension after it has been transformed. Both inverse transforms retain the original padded lengths and default backward normalization. Magnitude is computed only for the final crop. Refocus stacks and minimum projections use the same optimized routine, retaining reference projection batching and tie behavior. The installed `holorefocus` package still uses Rust; this PyTorch variant is benchmark code.

The selected default is `fft_strategy="pruned", first_axis="x", contiguous_fft=False`. Transforming x first lets us retain 4000 spatial columns before transforming y; Rust currently transforms y first and retains 5000 spatial rows. PyTorch accepts the cropped strided tensor for the second transform. Explicit compact transposes and y-first order remain selectable for other devices:

| PyTorch experiment | Mean resident time |
| --- | ---: |
| Two full FFT axes, then crop before magnitude | 84.525 ms |
| Pruned y-first, explicit contiguous layouts | 61.307 ms |
| Pruned x-first, explicit contiguous transpose | 59.905 ms |
| Pruned x-first, backend handles strides (default) | **58.515 ms** |

The y-first version uses the same crop order as Rust and already beats it. The full-axis control combines FFT-call restructuring with cropped magnitude; its gain should not be attributed solely to either change. Four preliminary five-trial layout runs informed the selection, followed by the independent 30-trial measurements above. The x-first contiguous run includes one slower sample; its raw samples and confidence interval are retained without exclusions.

The custom Rust workgroup/register FFT fusion cannot be specified through the public `torch.fft` API. PyTorch controls its native FFT plan; on this version of MPS it delegates to Apple's MPSGraph FFT. The portable PyTorch optimization uses separability, pruning, layout, and cropped magnitude rather than custom device shaders. See [PyTorch IFFT separability](https://docs.pytorch.org/docs/2.15/generated/torch.fft.ifft2.html) and the [versioned MPS implementation](https://raw.githubusercontent.com/pytorch/pytorch/v2.15.0/aten/src/ATen/native/mps/operations/FastFourierTransform.mm).

All **189 tests passed** with CPU and hardware GPU tests required. At full resolution, the selected optimized PyTorch output was **bit-for-bit equal to the original PyTorch output** at 5, 10, and 15 mm. This observation is specific to these inputs/device/version; other tested layouts and shapes are checked with floating-point tolerances. Against optimized Rust GPU, maximum absolute error was **1.55×10⁻⁶**. The tests also cover asymmetric crops, all four axis/layout variants, both pruning modes, signed and zero depths, evanescent components, output independence, and projection behavior.

Construction is outside the repeated-call timings: single resident-run observations were 0.473 s for optimized PyTorch, 0.512 s for original PyTorch, and 1.240 s for Rust. Confidence intervals describe within-run variation. GPU memory use cannot be inferred from process RSS. Source hashes, configurations, per-trial values, and actual strategies are preserved in the raw reports; the frozen reference is unchanged.

To reproduce in an IDE, select `backend = "python_gpu_optimized"` or `"python_gpu_optimized_host"` in `benchmark_refocus.py`, leaving `python_options = None` for the measured default. Use `python_options = {"first_axis": "y", "contiguous_fft": True}` for the y-first experiment, or `{"fft_strategy": "separable_full"}` for the full-axis control. In `validate_gpu.py`, set `include_python_optimized = True` for the four-backend full-resolution check.

Raw results:

- [Original PyTorch resident](results/python_gpu_pruning_comparison.json), [optimized PyTorch resident](results/python_gpu_pruned.json), [Rust resident](results/rust_gpu_pruning_comparison.json)
- [Original PyTorch host](results/python_gpu_host_pruning_comparison.json), [optimized PyTorch host](results/python_gpu_pruned_host.json), [Rust host](results/rust_gpu_host_pruning_comparison.json)
- [Y-first contiguous](results/python_gpu_pruned_y_contiguous.json), [x-first contiguous](results/python_gpu_pruned_x_contiguous.json), [full-axis control](results/python_gpu_separable_full.json)
- [Four-backend full-resolution validation](results/python_pruned_validation.json)

## Rust GPU optimization results — December 8, 2026

The optimized Rust GPU implementation now beats the original PyTorch GPU implementation on this machine. Seven fresh, sequential processes used the same image hash, optical parameters, 16384 × 16384 FFT domain, and depth sequence. Each discarded three warmups and measured 30 refocus calls. The frozen PyTorch reference is unchanged.

| Output available at end of timing | PyTorch MPS mean (95% interval) | Optimized Rust wgpu Metal mean (95% interval) |
| --- | ---: | ---: |
| GPU-resident | **98.664 ms** (98.489–98.843) | **80.865 ms** (80.728–81.000) |
| Host NumPy array | **100.976 ms** (100.809–101.138) | **88.141 ms** (87.940–88.351) |

Rust provides **1.22× the throughput** for resident results, reducing latency by **18.0%**. With host readback, it provides **1.15× the throughput**, reducing latency by **12.7%**. These timings include Python API wrapping and GPU completion. Preparation remains separate: a single constructor observation took 1.260 s for Rust versus 0.512 s for PyTorch, so the advantage applies to repeated refocusing of a prepared hologram, not necessarily a one-shot workload. Only Apple M4 Max / Metal has been validated; Vulkan and DirectX 12 performance is unmeasured.

Two independent changes remove unnecessary work:

1. **Crop between inverse FFT axes.** After transforming the first axis, spatial rows outside the final image cannot affect retained rows during the second axis. Transpose only the retained rows, then compute 5000 second-axis transforms instead of 16384. All frequency columns, original padding, and the original normalization remain intact.
2. **Fuse FFT stages.** Factor each 16384-point transform into a 1024-point transform in workgroup memory and a 16-point combination in registers. This replaces seven global passes per axis with two. The arithmetic stays complex64, with no approximation or changed propagation model.

The ablation runs isolate both improvements:

| Rust GPU strategy | Mean resident time | 95% interval |
| --- | ---: | ---: |
| Global FFT stages, full rows | 163.148 ms | 162.933–163.362 ms |
| Global FFT stages, pruned rows | 108.273 ms | 108.136–108.409 ms |
| Fused FFT stages, full rows | 121.600 ms | 121.440–121.763 ms |
| Fused FFT stages, pruned rows (default) | **80.865 ms** | 80.728–81.000 ms |

Together the changes cut the original Rust GPU time by **50.4%**, a **2.02× speedup**. Set `HOLOREFOCUS_GPU_FFT` to `global`/`fused` and `HOLOREFOCUS_GPU_CROP` to `full`/`pruned` before construction to reproduce the variants. The benchmark JSON records both requested settings and the actual native strategy. The PyTorch backend ignores these Rust-only settings.

Hardware timestamp profiling identifies the remaining work. The baseline's FFT passes accounted for 138.592 ms (86.7% of resolved stage time). In the optimized diagnostic profile, the first-axis local FFT takes 38.860 ms and its register stage 9.684 ms; the second axis takes 14.736 ms combined, transfer-function evaluation 11.756 ms, and the pruned transpose 2.896 ms. The first-axis FFT is now the largest target. These profiles insert separate compute passes; their sums must not be substituted for public-call timings. Crop timestamps were unresolved (zero counter difference), which does not mean the crop is free.

All **145 tests pass** with hardware GPU support required. Added cases exercise every strategy combination, rectangular transforms, asymmetric crops, boundary impulses, and two-pass fused FFTs up to length 16384. Independent full-resolution checks at 5, 10, and 15 mm give maximum absolute amplitude error **1.55×10⁻⁶** against PyTorch GPU and **2.39×10⁻⁷** against Rust CPU; normalized RMSE stays below **7.7×10⁻⁷** and **1.4×10⁻⁷**, respectively.

Raw results:

- [PyTorch GPU resident](results/python_gpu_optimized_comparison.json), [optimized Rust GPU resident](results/rust_gpu_optimized.json)
- [PyTorch NumPy readback](results/python_gpu_host_optimized_comparison.json), [optimized Rust NumPy readback](results/rust_gpu_host_optimized.json)
- [Global/full](results/rust_gpu_global_full.json), [global/pruned](results/rust_gpu_global_pruned.json), [fused/full](results/rust_gpu_fused_full.json)
- [Baseline stage profile](results/gpu_profile_baseline.json), [optimized stage profile](results/gpu_profile_optimized.json)
- [Full-resolution optimized numerical validation](results/gpu_optimized_validation.json)

Result files after the first run record a dirty working tree because earlier result JSON files were untracked. All seven timings use the same implementation commit, `a4df897`; no implementation edits occurred between runs. The confidence intervals describe variation within these serial runs, not a hardware-wide guarantee.

## Initial portable GPU results — December 8, 2026

The Rust GPU backend uses wgpu 31 and original WGSL radix-4/2 FFT kernels. On this machine it selected **Apple M4 Max / Metal**. The implementation also targets Vulkan and DirectX 12, but those backends have not been tested on other hardware here. No vendor FFT library or PyTorch is used by the Rust GPU path.

These are four fresh, sequential processes with identical image hashes, optical parameters, padded FFT grids, and depth sequences. Each includes three warmups followed by 30 measured trials. Resident measurements wait for the corresponding GPU submission to complete; Rust returns an independently owned cropped GPU buffer. Host-ready measurements include GPU completion, readback, and a usable NumPy array for both implementations. Every previous trial completes before the next timed call starts.

| Output available at end of timing | PyTorch MPS mean (95% interval) | Rust wgpu Metal mean (95% interval) |
| --- | ---: | ---: |
| GPU-resident | **98.808 ms** (98.659–98.952) | **162.351 ms** (162.150–162.556) |
| Host NumPy array | **101.359 ms** (101.197–101.526) | **170.601 ms** (170.380–170.821) |

Rust GPU takes **1.64× as long as PyTorch GPU** for resident results and **1.68× as long** for host-ready results. Compared with the earlier 215.523 ms Rust CPU mean, resident GPU execution is **1.33× faster**, a **24.7% reduction in time**. GPU acceleration helps this Rust implementation, but it does not justify replacing the existing PyTorch GPU path on this machine.

All **134 tests pass** with native GPU hardware required. Full-resolution validation at 5, 10, and 15 mm agrees with PyTorch GPU to a maximum absolute amplitude error of **1.38×10⁻⁶** and normalized RMSE below **8×10⁻⁷**. Against Rust CPU, maximum absolute error is at most **2.99×10⁻⁷**. This validation runs independently from the timings and uses isolated backend processes.

The GPU path retains spectrum, coefficients, and FFT scratch buffers on device. Initialization currently prepares the image and forward FFT on CPU before upload. Projections use GPU refocusing followed by per-depth readback and CPU minimum reduction. Power-of-two padded dimensions are required, and the full complex-plane binding must fit the hardware's limit (2 GiB for this benchmark). Unsupported hardware produces an error instead of a software fallback.

This initial portable FFT made separate global-memory passes for its stages. The optimized results above supersede this baseline and include stage fusion and profiling.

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
