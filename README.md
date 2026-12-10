# holorefocus

Refocus digital holograms in Python using a Rayleigh–Sommerfeld propagation kernel and PyTorch on CPU or GPU. `Hologram` converts dimensional inputs for a `DimensionlessHologram` core; both cache the image spectrum and propagation coefficient across depths.

The forward transform pads and transforms x first, then extends those transformed rows and transforms y. The inverse transform runs x first, crops that spatial axis, then transforms and crops y. This avoids redundant transforms while preserving the full padded frequency grid and both inverse-FFT normalization factors. Image calculations use `float32` and complex calculations use `complex64`.

On Apple M4 Max, the default 5000×4000 workload averaged **131.9 ms for construction + refocus**, or **88.4 ms for `new_frame` + refocus**, over 30 trials on main (`5d70859`). These are warmed, directly measured workflows. The first construction + refocus in a fresh process took **1.47 s**, including lazy first-refocus compilation/cache loading. See [the workflow comparisons, intervals, startup cost, and numerical checks](benchmarks/README.md#automatic-fft-sizing-on-main-5d70859).

## Install

From this checkout, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv sync --locked --extra test
```

Development uses **Python 3.12.8**, pinned in `.python-version`; uv reuses a matching installed interpreter or downloads it. Select `.venv/bin/python` in your IDE (`.venv/Scripts/python.exe` on Windows). Omit `--extra test` for runtime dependencies only.

The locked dependencies use uv's global cache with `link-mode = "hardlink"`. Matching package versions and compatible wheels share files when the environment and cache are on the same filesystem. `uv cache dir` shows the cache location. Use `uv sync --locked --offline --extra test` once the interpreter and dependencies are cached.

## Refocus an image

**Use one consistent length unit for wavelength, pixel pitch, and all depths.** The examples use metres. Micrometres or any other consistent unit give the same amplitudes; projection depths use the same unit. Supply positive, finite wavelength and pixel pitch values for your optical setup.

```python
import numpy as np
from holorefocus import Hologram

image = np.random.default_rng(0).random((256, 256), dtype=np.float32)
holo = Hologram(image, wavelength=532e-9, pixel_pitch=1.07e-6, device="auto")

amplitude = holo.refocus(0.010)                    # Tensor on holo.device
host_image = holo.refocus(0.010, output="numpy")   # NumPy array, includes readback
stack = holo.refocus([0.005, 0.010, 0.015])         # Tensor: (3, height, width)
projection = holo.minimum_amplitude_projection(
    0.005, 0.015, steps=20, output="numpy",
)                                                # NumPy: (height, width, 2)
```

See [examples/refocus.py](examples/refocus.py) for an IDE-ready script with configuration at the bottom.

Inputs may be NumPy arrays or PyTorch tensors. Images must be real, nonempty, two-dimensional arrays; inputs are converted to float32 on the selected device. An optional background must have the image's shape or shape `(1, 1)`. Background normalization clamps its denominator to float32 epsilon and clips negative normalized image values to zero.

`new_frame(image)` reuses this object's background, window, padding, device and propagation coefficient. It prepares an independent spectrum using staged padding; previous frames remain valid. The image must have the same shape. Unrelated holograms do not share optical data.

## Dimensionless core

`DimensionlessHologram(image, wavelength_per_pixel=...)` accepts the ratio
`wavelength / pixel_pitch`. Its `refocus` and projection distances are the phase
distance `kz = 2*pi*depth/wavelength`. Access it directly or through `holo.core`.
The dimensionless frequency coordinates are `q = wavelength_per_pixel * fftfreq(N)`.
Propagation uses the coefficient `i*q_squared/(1 + sqrt(1-q_squared))`, multiplied
by `kz` inside the exponential. This rationalized expression removes the uniform
carrier phase without changing amplitude and reduces float32 cancellation and
phase-rounding errors. The [angular-spectrum equation](https://phys.libretexts.org/Bookshelves/Optics/BSc_Optics_(Konijnenberg_Adam_and_Urbach)/06%3A_Scalar_diffraction_optics/6.04%3A_Angular_Spectrum_Method)
gives the underlying propagation law. Signed evanescent propagation is retained.

## Devices and outputs

- `device="auto"` (the default) selects CUDA, then Apple MPS, then CPU.
- `device="gpu"` selects CUDA or MPS and raises an error if neither is available.
- Explicit `"cpu"`, `"cuda"`, `"cuda:0"`, `"mps"`, or equivalent `torch.device` values select that device.

`refocus(depth, output="tensor")` accepts finite scalar depths or a one-dimensional array, tensor, or iterable such as a generator. A scalar, including a zero-dimensional NumPy array or tensor, returns `(height, width)`. A sequence returns `(depth_count, height, width)`, including `(1, height, width)` for `[depth]`. Higher-dimensional depth inputs are rejected. Tensor output remains on the selected device; `output="numpy"` returns a host float32 array.

Returned results remain valid after later calls. Tensor results retain autograd for tensor inputs; NumPy output detaches from autograd.

`minimum_amplitude_projection(min_depth, max_depth, *, steps, batch_size=1, output="tensor")` requires an explicit number of steps and returns `(height, width, 2)`: channel 0 is minimum amplitude and channel 1 is its depth in the constructor's length unit. It samples both endpoints when `steps > 1`, and retains the first sampled depth on ties. The default tensor stays on the selected device; use `output="numpy"` for a host array.

For large images, keep projection `batch_size=1` initially. Projection batches bound temporary depth-stack memory. A regular multi-depth `refocus` call processes all requested depths together, so its memory use grows with the number of depths; use separate calls when needed. Padding also matters: inspect `padded_shape` for the selected FFT domain and its memory requirements.

For inference with gradient-enabled input tensors, wrap construction and calls in `torch.no_grad()` to avoid retaining autograd graphs across batches.

## Constructor options

`Hologram(image, *, wavelength, pixel_pitch, ...)` accepts only `image` positionally. Construction prepares the spectrum and kernel; call `refocus` or `minimum_amplitude_projection` to calculate a result.

| Argument | Default | Meaning |
| --- | --- | --- |
| `image` | Required | Real 2-D NumPy array or tensor. |
| `wavelength` | Required | Positive wavelength in your chosen length unit. |
| `pixel_pitch` | Required | Positive pixel spacing in the same unit. |
| `background` | `None` | Normalization frame, image-shaped or `(1, 1)`. |
| `padding_factor` | `1.0` | Nonnegative symmetric margin: `int(factor * dimension)` on each side. |
| `fft_size` | `"auto"` | Choose efficient FFT dimensions; `"exact"` keeps geometric padding, `"power2"` rounds both axes. |
| `apodization` | `"hann"` | Hann taper; `None` disables it. |
| `padding_mode` | `"replicate"` | `"constant"`, `"replicate"`, `"reflect"`, or `"circular"`. |
| `padding_value` | `0.0` | Value used for constant padding. |
| `device` | `"auto"` | Device selection described above. |
| `fusion` | `"auto"` | Automatic pointwise fusion, `"eager"` to disable, or `"compiled"` to request compilation explicitly. |

Hann apodization precedes padding; it does not replace the propagation margin. Reflect and circular padding follow PyTorch's size restrictions. Changing optical or preprocessing settings requires constructing a new `Hologram`.

FFT sizing runs after geometric padding. Automatic sizing considers rounding
neither, either, or both dimensions to their next powers of two. It uses an
offline CPU/MPS cost model, without benchmarking during construction. The score
balances construction + refocusing with `new_frame()` + refocusing, requiring
at least a 5% predicted saving before rounding. Extra cells extend the
bottom/right edges using the selected padding mode; requested
geometric margins and output crop coordinates remain unchanged. Other backends
retain the exact geometric size unless `fft_size="power2"` is requested.
Grid changes can change the refocused amplitudes; this is an efficiency
policy, not an error bound. Use `fft_size="exact"` to disable extra FFT padding.
For many depths on one cached spectrum, `fft_size="power2"` can be faster;
automatic sizing balances preparation and refocusing costs.

Inspect `device`, `original_shape`, and `padded_shape` for device/layout metadata.
`holo.wavelength` and `holo.pixel_pitch` retain dimensional optical settings.
Dimensionless preprocessing settings, `crop_region`, and the read-only cached
`spectrum` and `unit_kernel` tensors belong to `holo.core`.

## Pointwise fusion

On Apple MPS, `fusion="auto"` uses `torch.compile` to generate the propagation
exponential and multiply it by the cached spectrum in one kernel. It applies to
FFT grids with at least 2048² elements whose frequencies are safely within the
propagating band. This avoids large intermediate arrays; the FFTs are unchanged.
CPU, CUDA, smaller grids, evanescent cases and automatic differentiation use
the eager expression by default. These paths retain the same propagation law.

Compilation is lazy: constructing a hologram does not compile the propagation
kernel. The first refocus for a new layout is slower; subsequent same-layout
holograms and `new_frame()` calls reuse compiled code. Up to 32
compiled layouts/contexts are cached per process, with no optical tensors or
refocused results retained in that cache. Unsupported automatic compilation
warns once and falls back to eager execution; explicit `fusion="compiled"`
raises on compilation failure. Both reverse and forward automatic
differentiation use eager execution even with that explicit setting.
`holorefocus.propagation_product.compilation_diagnostics()` reports cache status
and any fallback reason. Use `fusion="eager"` for latency comparisons or to
avoid compilation startup cost.

## Development and measurements

Adaptive error-based padding remains on `codex/dimensionless-adaptive-refocus`.
Main combines fixed geometric `padding_factor` with automatic FFT sizing.

```bash
uv run --locked --extra test pytest -q
uv build
```

A standard pip wheel build is also supported: `python -m pip wheel . --no-deps -w dist`.

GPU operations are asynchronous. Timings must wait for device completion, and must state whether host readback is included. The [benchmark protocol and results](benchmarks/README.md) separate initialization, warmups, completed GPU work, and host output; use that harness for comparisons.
