# holorefocus

`holorefocus` is a small Python package for refocusing digital holograms with a Rayleigh-Sommerfeld transfer kernel implemented in PyTorch. The importable Python package is `holorefocus`.

The original project was a single script that mixed image preparation, diffraction math, analysis utilities, and an ad hoc example block in one file. This repository turns that into a package with a clear `src/` layout, tests, CI, and documentation.

## What Changed

- The code now ships as an installable package instead of a single script.
- Helper logic that does not belong inside the main class has been moved into focused modules.
- Public function and module names now follow snake_case naming.
- The preprocessing path now supports Hann-window apodization before padding to reduce edge ringing during propagation.
- Minimum-amplitude projection is implemented as a reusable analysis function and called through the class.

## Package Layout

```text
holorefocus/
├── .github/workflows/ci.yml
├── .python-version
├── README.md
├── pyproject.toml
├── uv.lock
├── src/holorefocus
│   ├── __init__.py
│   ├── analysis.py
│   ├── hologram.py
│   ├── preprocessing.py
│   └── propagation.py
└── tests
    ├── test_hologram.py
    └── test_preprocessing.py
```

## Installation

From the repository root, use [uv](https://docs.astral.sh/uv/) to create or update the project environment and install the package in editable mode, including the test tools:

```bash
uv sync --locked --extra test
```

The `.python-version` file pins the development interpreter to **Python 3.12.8**. uv reuses an installed matching interpreter or downloads it if needed. The package itself continues to support Python 3.10 and newer.

Dependencies are locked in `uv.lock`. The project sets `link-mode = "hardlink"` so compatible wheels share files with uv's global cache instead of creating independent copies in each environment when the cache and environment are on the same filesystem. Reuse depends on matching package versions and compatible wheels as well as the Python version. `uv cache dir` shows the cache location; this project does not use a local cache.

In your IDE, select `.venv/bin/python` as the project interpreter (`.venv/Scripts/python.exe` on Windows). Environment activation is optional when using `uv run`.

For an offline sync after the required dependencies and interpreter have been cached:

```bash
uv sync --locked --offline --extra test
```

## Quick Start

```python
import torch

from holorefocus import Hologram

raw_hologram = torch.rand(1024, 1024)

holo = Hologram(
    image=raw_hologram,
    wavelength=532e-9,
    pixel_pitch=1.07e-6,
    padding_factor=1.0,
    apodization="hann",
)

refocused = holo.refocus(0.01)
depth_stack = holo.refocus([0.005, 0.010, 0.015])
minimum_projection = holo.minimum_amplitude_projection(0.001, 0.050, steps=250)
```

## Design Notes

### Refocusing Pipeline

1. The input hologram is normalized by an optional background image.
2. The normalized hologram is clamped to non-negative values.
3. A 2D Hann window can be applied to taper the field near the boundaries.
4. The image is padded to provide propagation margin and can optionally be expanded to the next power-of-two FFT size.
5. The FFT of the padded hologram and the unit Rayleigh-Sommerfeld kernel are cached.
6. Refocusing at one or more depths reuses those cached tensors.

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

If PyTorch is not available in the active environment, the tests are written to skip cleanly rather than fail during collection.

Build the wheel and source distribution with `uv build`.
