# holorefocus

Refocus digital holograms in Python using a Rayleigh–Sommerfeld propagation kernel and PyTorch on CPU or GPU. Create one `Hologram` and reuse its cached spectrum and propagation kernel across depths.

The optimized inverse transform runs x first, crops that spatial axis, then transforms and crops y. It preserves the full propagation padding and both inverse-FFT normalization factors. Image calculations use `float32` and complex calculations use `complex64`.

For the 5000×4000 benchmark on Apple M4 Max, refocusing with NumPy output averaged **61.0 ms**, down from **100.9 ms**; ten-depth projections were **2.06× faster**. See [the measurements and validation](benchmarks/README.md) for the 30-trial protocol and raw results.

## Install

From this checkout, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv sync --locked --extra test
```

Development uses **Python 3.12.8**, pinned in `.python-version`; uv reuses a matching installed interpreter or downloads it. Select `.venv/bin/python` in your IDE (`.venv/Scripts/python.exe` on Windows). Omit `--extra test` for runtime dependencies only.

The locked dependencies use uv's global cache with `link-mode = "hardlink"`. Matching package versions and compatible wheels share files when the environment and cache are on the same filesystem. `uv cache dir` shows the cache location. Use `uv sync --locked --offline --extra test` once the interpreter and dependencies are cached.

## Refocus an image

**Wavelength, pixel pitch, and all depths are in metres.** Supply positive, finite wavelength and pixel pitch values for your optical setup.

```python
import numpy as np
from holorefocus import Hologram

image = np.random.default_rng(0).random((256, 256), dtype=np.float32)
holo = Hologram(image, wavelength=532e-9, pixel_pitch=1.07e-6, device="auto")

amplitude = holo.refocus(0.010)                    # Tensor on holo.device
host_image = holo.refocus(0.010, output="numpy")   # NumPy array, includes readback
stack = holo.refocus([0.005, 0.010, 0.015])         # Tensor: (3, height, width)
projection = holo.minimum_amplitude_projection(
    0.005, 0.015, steps=20, batch_size=1,
)                                                # NumPy: (height, width, 2)
```

See [examples/refocus.py](examples/refocus.py) for an IDE-ready script with configuration at the bottom.

Inputs may be NumPy arrays or PyTorch tensors. Images must be real, nonempty, two-dimensional arrays; inputs are converted to float32 on the selected device. An optional background must have the image's shape or shape `(1, 1)`. Background normalization clamps its denominator to float32 epsilon and clips negative normalized image values to zero.

## Devices and outputs

- `device=None` or `"auto"` selects CUDA, then Apple MPS, then CPU.
- `device="gpu"` selects CUDA or MPS and raises an error if neither is available.
- Explicit `"cpu"`, `"cuda"`, `"cuda:0"`, `"mps"`, or equivalent `torch.device` values select that device.

`refocus(depth, output="tensor")` accepts a finite scalar, array, tensor, or iterable such as a generator. One depth returns `(height, width)`; multiple depths return `(depth_count, height, width)`. Tensor output remains on the selected device. `output="numpy"` returns a host float32 array.

Earlier results remain valid after later calls. On CPU, NumPy refocus output shares storage with the corresponding cached `refocused_hologram` tensor, so mutations are visible through both. Tensor results retain autograd for tensor inputs; NumPy output detaches from autograd.

`minimum_amplitude_projection(min_depth, max_depth, *, steps=1000, batch_size=10, output="numpy")` returns `(height, width, 2)`: channel 0 is minimum amplitude and channel 1 is its depth in metres. It samples both endpoints when `steps > 1`, and retains the first sampled depth on ties. Use `output="tensor"` to keep the result on the selected device.

For large images, start with projection `batch_size=1`. Projection batches bound temporary depth-stack memory. A regular multi-depth `refocus` call processes all requested depths together, so its memory use grows with the number of depths; use separate calls when needed. Padding also matters: a 5000×4000 image with the defaults has a 16384×16384 FFT domain.

For inference with gradient-enabled input tensors, wrap construction and calls in `torch.no_grad()` to avoid retaining autograd graphs across batches.

## Constructor options

Existing positional constructor arguments remain supported; keywords make optical settings easier to read.

| Argument | Default | Meaning |
| --- | --- | --- |
| `image` | Required | Real 2-D NumPy array or tensor. |
| `wavelength` | Required | Positive wavelength in metres. |
| `pixel_pitch` | Required | Positive pixel spacing in metres. |
| `background` | `None` | Normalization frame, image-shaped or `(1, 1)`. |
| `depth` | `0.0` | Initial depth or depths to refocus during construction. |
| `padding_factor` | `1.0` | Nonnegative symmetric margin: `int(factor * dimension)` on each side. |
| `use_next_power_of_two` | `True` | Extend the padded bottom/right edges to power-of-two dimensions. |
| `apodization` | `"hann"` | Hann taper; `None` or `"none"` disables it. |
| `padding_mode` | `"replicate"` | `"constant"`, `"replicate"`, `"reflect"`, or `"circular"`. |
| `padding_value` | `0.0` | Value used for constant padding. |
| `device` | `None` | Device selection described above. |

Hann apodization precedes padding; it does not replace the propagation margin. Reflect and circular padding follow PyTorch's size restrictions. Changing optical or preprocessing settings requires constructing a new `Hologram`.

Inspect `device`, `original_shape`, `padded_shape`, and `crop_region` for device/layout metadata. `current_depths` records the latest refocus depths. Constructor settings are also available as attributes: `wavelength`, `pixel_pitch`, `padding_factor`, `apodization`, `padding_mode`, and `padding_value`.

The preparation tensors are `raw_hologram`, `windowed_hologram`, `padded_hologram`, `spectrum`, and `unit_kernel`; treat cached state as read-only. `refocused_hologram` and `minimum_projection` expose the latest corresponding results.

## Development and measurements

```bash
uv run --locked --extra test pytest -q
uv build
```

A standard pip wheel build is also supported: `python -m pip wheel . --no-deps -w dist`.

GPU operations are asynchronous. Timings must wait for device completion, and must state whether host readback is included. The [benchmark protocol and results](benchmarks/README.md) separate initialization, warmups, completed GPU work, and host output; use that harness for comparisons.
