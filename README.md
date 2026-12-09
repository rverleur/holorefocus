# holorefocus

`holorefocus` refocuses digital holograms with a Rayleigh-Sommerfeld transfer kernel. This experimental branch implements the numerical pipeline in Rust with a thin Python API and CPU or optional portable GPU execution. It accepts NumPy arrays or CPU PyTorch tensors. NumPy callers do not need PyTorch installed.

The original PyTorch implementation is preserved under `benchmarks/python_reference/` for numerical checks and reproducible CPU/GPU comparisons. The latest direct 5000×4000 comparison averages **59.019 ms for optimized PyTorch** and **81.436 ms for optimized Rust** on the Apple M4 Max (30 synchronized trials; no host readback). MATLAB adapters also work: usable MATLAB single outputs average **64.569 ms through Python** and **89.386 ms through native Rust MEX**. The optimized PyTorch experiment lives in [benchmarks/python_optimized.py](benchmarks/python_optimized.py). See [the benchmark protocol and results](benchmarks/README.md) for the forwarding-MEX comparison, numerical validation, and earlier measurements.

Normalization, Hann apodization, padding, FFTs, propagation, and minimum-amplitude projection execute in Rust. The CPU engine uses RustFFT and Rayon. The GPU engine uses wgpu compute shaders through Metal, Vulkan, or DirectX 12. Both cache propagation state and reuse scratch buffers. Each returned image owns its data and remains valid after another refocus call.

## Package Layout

```text
holorefocus/
├── .github/workflows/ci.yml
├── .python-version
├── Cargo.toml
├── Cargo.lock
├── README.md
├── pyproject.toml
├── uv.lock
├── rust/src/
│   ├── lib.rs
│   ├── core.rs
│   ├── python.rs
│   ├── ffi.rs
│   └── gpu.rs
├── rust/include/holorefocus.h
├── matlab/
├── benchmarks/
├── src/holorefocus
│   ├── __init__.py
│   ├── _arrays.py
│   ├── analysis.py
│   ├── hologram.py
│   ├── preprocessing.py
│   └── propagation.py
└── tests
    ├── test_hologram.py
    ├── test_preprocessing.py
    ├── test_rust_parity.py
    ├── test_native_helpers.py
    ├── test_gpu.py
    └── test_gpu_optimizations.py
```

## Installation

Install a Rust toolchain with Cargo, then use [uv](https://docs.astral.sh/uv/) from the repository root. Maturin builds the native extension in release mode. Include the test extra to install pytest and the PyTorch benchmark reference dependencies:

```bash
uv sync --locked --extra test
```

The `.python-version` file pins the development interpreter to **Python 3.12.8**. uv reuses an installed matching interpreter or downloads it if needed. The package metadata supports Python 3.10 and newer. For the NumPy-only runtime, omit `--extra test`.

Dependencies are locked in `uv.lock`. The project sets `link-mode = "hardlink"` so compatible wheels share files with uv's global cache instead of creating independent copies in each environment when the cache and environment are on the same filesystem. Reuse depends on matching package versions and compatible wheels as well as the Python version. `uv cache dir` shows the cache location; this project does not use a local cache.

In your IDE, select `.venv/bin/python` as the project interpreter (`.venv/Scripts/python.exe` on Windows). Environment activation is optional when using `uv run`.

For an offline sync after the interpreter, Python build dependencies, and Rust crates have been cached:

```bash
uv sync --locked --offline --extra test
```

## Quick Start

```python
import numpy as np

from holorefocus import Hologram

raw_hologram = np.random.default_rng(0).random((1024, 1024), dtype=np.float32)

holo = Hologram(
    image=raw_hologram,
    wavelength=532e-9,
    pixel_pitch=1.07e-6,
    padding_factor=1.0,
    apodization="hann",
    threads=12,
)

refocused = holo.refocus(0.01)
depth_stack = holo.refocus([0.005, 0.010, 0.015])
minimum_projection = holo.minimum_amplitude_projection(0.001, 0.050, steps=250)
```

NumPy input returns NumPy refocus images; CPU PyTorch input returns CPU tensors. Projections always return NumPy arrays with amplitude and depth channels. The Rust backend defaults to CPU and does not provide PyTorch autograd. `threads` defaults to the logical CPU count. The `raw_hologram`, `windowed_hologram`, `padded_hologram`, `spectrum`, and `unit_kernel` properties return diagnostic snapshots; changing them does not change the engine's internal state.

## Portable GPU Execution

Select the native GPU explicitly:

```python
gpu_holo = Hologram(
    image=raw_hologram,
    wavelength=532e-9,
    pixel_pitch=1.07e-6,
    device="gpu",
    threads=12,
)
print(gpu_holo.gpu_info)

# Keep the result on the GPU, waiting for actual completion when needed.
resident = gpu_holo.refocus_gpu(0.01)
resident.synchronize()
host_image = resident.to_numpy()

# The regular API includes readback and supports depth stacks.
host_stack = gpu_holo.refocus([0.005, 0.010, 0.015])
```

The native backend selects a hardware adapter through Metal on macOS, Vulkan, or DirectX 12. Metal has been tested on an Apple M4 Max; other backend/hardware combinations have not been exercised here. A missing or insufficient GPU produces a clear error instead of silently falling back to CPU. Input arrays are still supplied in host memory.

GPU execution requires power-of-two padded dimensions, as produced by the default `use_next_power_of_two=True`. Each complex FFT plane must fit the adapter's storage-buffer binding limit. The 5000×4000 benchmark pads to 16384×16384 and requires a 2 GiB complex-plane binding, several GiB of device memory, and CPU memory for preparation. Smaller or restricted adapters may require smaller images or the CPU backend.

Preparation and the initial forward FFT run on the Rust CPU engine once, then the spectrum and kernel are uploaded. Every GPU refocus computes its transfer function, both inverse FFT axes, and cropped amplitude in GPU shaders. A float32 phase lookup table avoids relying on shader trigonometry for large arguments. `refocus_gpu` returns an independent resident image; `refocus` includes readback. GPU projections currently read back each depth and reduce minima on the CPU. The `threads` setting controls CPU preparation and reduction, not GPU workgroup counts.

The optimized path fuses FFT stages in workgroup memory and registers. After the first inverse FFT axis, it retains only the spatial rows needed in the final crop before transposing and transforming the second axis. This preserves the original padded transform and normalization; it does not reduce the propagation margin. At the benchmark size, the second axis processes 5000 rows instead of 16384, and each FFT axis uses two global passes instead of seven. Larger transform lengths fall back to the global radix-4/2 implementation.

For controlled comparisons, set `HOLOREFOCUS_GPU_FFT=global` or `fused` and `HOLOREFOCUS_GPU_CROP=full` or `pruned` before constructing a GPU object. Defaults are `fused` and `pruned`; `gpu_info` reports the actual strategy. `benchmarks/profile_gpu.py` records diagnostic hardware timestamps. It inserts separate compute passes and is not a substitute for synchronized public-call timing.

## Design Notes

### Refocusing Pipeline

1. The input hologram is normalized by an optional background image.
2. The normalized hologram is clamped to non-negative values.
3. A 2D Hann window can be applied to taper the field near the boundaries.
4. The image is padded to provide propagation margin and can optionally be expanded to the next power-of-two FFT size.
5. The FFT of the padded hologram and the unit Rayleigh-Sommerfeld kernel are cached.
6. Refocusing at one or more depths reuses those cached arrays and FFT workspaces. Multi-depth outputs and projections are computed one depth at a time to bound working memory. Projection `batch_size` is retained for API compatibility and validation; it does not change the Rust engine's one-depth-at-a-time execution.

### Why Hann Windowing

The original script relied entirely on large padding to keep edge discontinuities from folding back into the propagated image. A Hann window does not replace padding, but it reduces the sharp transition at the image boundary so less high-frequency ringing is injected into the propagation step. The default package behavior keeps padding and adds Hann apodization on top.

By default the package still uses replicate padding for the geometric margin around the image. That keeps the padding behavior close to the original implementation while the Hann taper reduces the hard edge that would otherwise diffract back into the crop region.

### Public API

- `Hologram`: Main stateful object for refocusing and projection analysis.
- `Hologram.refocus(...)`: Refocus at one depth or a stack of depths.
- `Hologram.minimum_amplitude_projection(...)`: Compute a min-amplitude projection and matching depth map.

## Development

Run tests with:

```bash
uv run --locked --extra test pytest -q
```

After changing Rust sources, rebuild the extension with:

```bash
uv sync --locked --extra test --reinstall-package holorefocus
```

Build the wheel and source distribution with `uv build`. Wheels contain a platform-specific Rust extension; source installs require Cargo. CPU execution needs no GPU. GPU execution uses the operating system's graphics API and drivers, without CUDA or an external FFT library.

GPU tests skip when no hardware adapter is available. To require and exercise GPU support explicitly, run `HOLOREFOCUS_TEST_GPU=1 uv run --locked --extra test pytest -q` with hardware access.

## Shared Native Core and MATLAB Adapters

The computation now lives in a Python-independent Rust core. The Python extension is an optional default Cargo feature; `cargo build --release --no-default-features --target-dir target/native` builds a standalone library without Python, NumPy, or PyTorch linkage. The [versioned C interface](rust/include/holorefocus.h) exposes CPU/GPU creation, single-depth refocusing, output ownership, completion waits, readback, metadata, and destruction. The Python API and native MATLAB MEX adapter use the same numerical kernels.

The C interface uses opaque handles, explicit buffer lengths, row/column-major layout flags, versioned structures, and status codes. It copies input data during creation and fills caller-owned float32 output buffers. Resident GPU outputs can outlive their engine. The MEX allocates MATLAB-owned `single` arrays and asks Rust to fill them in column-major order. This initial native adapter exposes refocusing; the C/MEX interfaces do not yet expose the Python API's depth stacks, background argument, or minimum projections.

For the optimized PyTorch experiment, `matlab/holorefocus_python.m` uses MATLAB's supported in-process Python interface and retains a prepared Python session. `holorefocus_python_mex` is a small forwarding MEX over that same adapter. It does not compile Python or replace PyTorch's FFT implementation. MATLAB R2025b with the project's Python 3.12.8 environment has been tested on Apple silicon.

From a fresh MATLAB session with the repository as the current directory:

```matlab
addpath('matlab');
build_mex();         % Standalone Rust library and native MEX, release mode
build_python_mex();  % Optional forwarding MEX for the Python comparison

pyenv(Version=fullfile(pwd, '.venv', 'bin', 'python'), ExecutionMode='InProcess');
insert(py.sys.path, int32(0), pwd);
image = rand(5000, 4000, 'single');
options = struct('device', 'gpu', 'threads', 12, ...
    'wavelength', 532e-9, 'pixel_pitch', 1.07e-6);

pythonHandle = holorefocus_python('create', image, options);
rustHandle = holorefocus_mex('create', image, options);
pythonImage = holorefocus_python('refocus', pythonHandle, 0.01);
rustImage = holorefocus_mex('refocus', rustHandle, 0.01);
holorefocus_python('destroy', pythonHandle);
holorefocus_mex('destroy', rustHandle);
```

On Windows, use `.venv/Scripts/python.exe` for `pyenv`. The native Rust MEX does not require configuring or loading Python. Build artifacts go in ignored `matlab/build`. Build and runtime behavior have been exercised on macOS; Linux/Windows build paths still need testing on those systems. `test_adapters` checks GPU parity, layouts, output independence, and handle cleanup. `benchmarks/benchmark_matlab.py` runs full comparisons in separate MATLAB processes with temporary preferences, preserving the user's MATLAB Python settings. See [benchmark results](benchmarks/README.md).

Both adapters return ordinary MATLAB `single` arrays. Their optional `'resident'` mode waits for completed GPU computation without delivering a MATLAB `gpuArray`; it is a diagnostic timing mode. All steady-state FFT and propagation data use float32/complex64. Double-precision optical settings and phase-table construction occur during setup, outside repeated refocusing.

Remaining performance opportunities that preserve the propagation model and padding settings include:

- Keep projection minima and their depths on the GPU, downloading only the final projection instead of every refocused plane.
- Copy mapped GPU readback into caller-owned output buffers without an intermediate vector, and offer explicit output reuse to reduce allocations.
- Share immutable FFT plans, compiled GPU pipelines, and lookup tables across instances while keeping mutable workspaces separate.

The Python or MATLAB wrapper primarily handles array exchange and ownership. FFT implementation, memory traffic, and GPU transfers are the main performance concerns; changing the wrapper language alone is not expected to provide the same gains.
