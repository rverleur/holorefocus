# holorefocus

`holorefocus` refocuses digital holograms with a Rayleigh-Sommerfeld transfer kernel. This experimental branch implements the numerical pipeline in Rust with a thin Python API. It runs on the CPU and accepts NumPy arrays or CPU PyTorch tensors. NumPy callers do not need PyTorch installed.

The original PyTorch implementation is preserved under `benchmarks/python_reference/` for numerical checks and reproducible CPU comparisons. See [the benchmark protocol and results](benchmarks/README.md).

Normalization, Hann apodization, padding, FFTs, propagation, and minimum-amplitude projection execute in Rust. The engine uses RustFFT and a Rayon thread pool, caches its propagation state, and reuses scratch buffers. Each returned image owns its data and remains valid after another refocus call.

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
├── rust/src/lib.rs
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
    └── test_rust_parity.py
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

NumPy input returns NumPy refocus images; CPU PyTorch input returns CPU tensors. Projections always return NumPy arrays with amplitude and depth channels. The Rust backend defaults to CPU, rejects GPU devices, and does not provide PyTorch autograd. `threads` defaults to the logical CPU count. The `raw_hologram`, `windowed_hologram`, `padded_hologram`, `spectrum`, and `unit_kernel` properties return diagnostic snapshots; changing them does not change the engine's internal state.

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

Build the wheel and source distribution with `uv build`. Wheels contain a platform-specific Rust extension; source installs require Cargo. The runtime Rust core does not depend on CUDA, Metal, or a system FFT library.
