# Python refocusing benchmarks

`python_reference/` is a byte-for-byte copy of the five original package files
from commit `acc0272252b207e1ed1d93f392e9afe05da6446c`. Its provenance and hashes
are recorded in `reference_manifest.json` and checked before use. The `current`
backend imports the installed `holorefocus.Hologram` and records the actual
loaded source files, so the measured package can be identified. The frozen
reference is a test fixture only; it is not an installed compatibility API.

## Recorded results before API cleanup (`f67e49c`)

On Apple M4 Max with 128 GiB RAM, using MPS, Python 3.12.8, PyTorch 2.15.0,
and NumPy 2.5.5, the optimized package at `f67e49c` gave these results. Each of the six
cases ran in a fresh process with three warmups and 30 synchronized measurements.
All runs used package source from commit `f67e49c`. These historical reports
remain unchanged; they do not measure the later preparation-only API cleanup.

| Operation | Original mean, ms (95% interval) | Optimized `f67e49c` mean, ms (95% interval) | Speedup |
| --- | ---: | ---: | ---: |
| Refocus, device tensor | 98.902 (98.735–99.071) | **60.675** (59.897–61.836) | **1.63×** |
| Refocus, host NumPy array | 100.867 (100.674–101.050) | **61.027** (60.417–62.168) | **1.65×** |
| Ten-depth minimum projection, host NumPy array | 1360.161 (1358.023–1362.502) | **660.834** (655.399–665.892) | **2.06×** |

Mean latency decreases by 38.7%, 39.5%, and 51.4%, respectively. These are
repeated calls on a prepared hologram; constructor time is excluded. Every raw
sample is retained, including current resident calls of 73.188 and 69.047 ms
and a current host call of 76.921 ms. The bootstrap intervals describe variation
within each run, not variation between runs, devices, or hardware platforms.

Full-resolution validation was **bitwise equal** to the original at 5, 10,
and 15 mm and for both channels of the ten-depth projection: zero amplitude
or depth-map mismatches. This equality describes the tested input, device, and
software versions; it is not a bitwise guarantee across all FFT backends.
The functional suite also passed **132 tests**, including CPU and hardware-GPU
coverage. Validation ran separately from timing.

Raw reports:

- Device tensor: [original](results/reference_resident.json), [current](results/current_resident.json).
- Host NumPy array: [original](results/reference_host.json), [current](results/current_host.json).
- Ten-depth projection: [original](results/reference_projection.json), [current](results/current_projection.json).
- [Full-resolution numerical validation](results/validation.json).

## API cleanup and new measurements

The current constructor prepares the spectrum and kernel without taking a
depth or rendering an initial image. Refocusing is an explicit `refocus(depth)`
call. Host timings use `refocus(depth, output="numpy")`, and projection timings
request NumPy output explicitly. The harness reads dtype/device metadata from
the cached spectrum and does not depend on removed diagnostic image attributes.

The original fixture still renders its default zero-depth image during
construction. New reports record this difference in `construction_scope`;
constructor durations are not equivalent-work comparisons. Both backends still
receive three warmups before repeated-call timing. New timing reports go under
`results/api_cleanup/`, preserving the earlier six cases above.

The simplified API at `d12bd1c` was measured on the same M4 Max with three
warmups and 30 synchronized trials in each fresh process:

| Operation | Mean, ms (95% interval) |
| --- | ---: |
| Refocus, device tensor | **58.535** (58.446–58.624) |
| Refocus, host NumPy array | **60.060** (58.972–62.144) |
| Ten-depth projection, host NumPy array | **623.319** (622.659–624.019) |

All samples are retained. These are new runs, not an isolated measurement of
the effect of each API change. The updated suite passed **152 CPU/GPU tests**,
and the three full-size refocused images plus both projection channels remained
bitwise equal to the original. The Python wheel and source distribution build
successfully.

Raw reports: [device tensor](results/api_cleanup/current_resident.json),
[NumPy output](results/api_cleanup/current_host.json),
[projection](results/api_cleanup/current_projection.json), and
[numerical validation](results/api_cleanup/validation.json).

## Staged forward padding

`padding_reference/` freezes the preparation-only package at `bdf2b0a`, before
staged forward padding. Its manifest records all five source hashes. Unlike the
original fixture, this baseline has the same constructor scope and pruned inverse
transform as the current package, isolating the forward-preparation change.

Preparation now pads x, transforms the original rows, extends those transformed
rows with the original y-padding rules, and transforms y. Both geometric and
power-of-two padding stages remain separate. A transformed constant row handles
nonzero constant padding. Complex64 input to the first FFT preserves the original
complex-transform arithmetic rather than selecting a real-input FFT algorithm.

For the default 5000×4000 input and 16384×16384 padded grid, this removes about
34.7% of forward FFT arithmetic. With exactly threefold padding on both axes,
one pass saves two thirds of its work, so the whole forward transform saves about
one third. These are arithmetic estimates, not elapsed-time predictions.

Every refocus and projection batch already crops x between the inverse x and y
transforms. The first inverse transform still needs the complete propagated
frequency grid; its rows are not disposable spatial padding. Forward preparation
is cached once per hologram, so its improvement affects setup, not repeated depths.

Configure `benchmark_preparation.py` and `validate_preparation.py` at their IDE
entry points. They default to `results/separable_padding/`. Preparation benchmarks
compare `reference_bdf2` and `current`, each with three warmups and 30 trials:

- `pad_fft` starts with the same normalized, windowed device tensor and includes
  every padding operation, index-map transfer, both FFTs, and synchronization.
- `constructor` includes the complete public constructor from a host float32
  tensor. Neither implementation renders an initial image. Prior engines/results
  are released outside timing; normal allocator caches remain enabled.

The separate validator compares every complex spectrum value, three refocused
images, and both projection channels in isolated processes. For strict numerical
checks, set all four error limits to zero. Steady refocusing can be compared with
`benchmark_python.run_benchmarks(backends=("reference_bdf2", "current"),
output_directory="benchmarks/results/separable_padding")`.

### Results at `2a81e4e`

The same M4 Max/MPS workload, three warmups, and 30 synchronized measurements
per fresh process produced the following means. All samples are retained.

| Operation | Before, ms (95% interval) | Staged padding, ms (95% interval) |
| --- | ---: | ---: |
| Padding and forward FFT | [64.440 (64.328–64.558)](results/separable_padding/reference_bdf2_pad_fft.json) | [49.443 (49.295–49.583)](results/separable_padding/current_pad_fft.json) |
| Complete warm constructor | [131.323 (131.131–131.514)](results/separable_padding/reference_bdf2_constructor.json) | [117.363 (116.599–118.201)](results/separable_padding/current_constructor.json) |
| Refocus, device tensor | [59.228 (59.078–59.382)](results/separable_padding/reference_bdf2_resident.json) | [59.041 (58.890–59.197)](results/separable_padding/current_resident.json) |
| Refocus, host NumPy array | [60.423 (59.463–61.932)](results/separable_padding/reference_bdf2_host.json) | [59.263 (59.132–59.397)](results/separable_padding/current_host.json) |
| Ten-depth projection, host NumPy array | [620.404 (619.709–621.115)](results/separable_padding/reference_bdf2_projection.json) | [628.865 (626.969–630.777)](results/separable_padding/current_projection.json) |

Forward preparation takes **23.3% less time** (1.30× faster); the complete warm
constructor takes **10.6% less time**. Repeated refocusing has no additional
algorithmic improvement: the inverse path is unchanged. The projection was
1.4% slower in this run. Small steady-state differences are not evidence of a
refocusing speedup; the intervals describe within-run variation only.

The [full-spectrum and output validation](results/separable_padding/validation.json)
used zero error tolerances. The complete 16384×16384 complex spectrum, refocused
amplitudes at 5/10/15 mm, and both ten-depth projection channels were **bitwise
equal** to the previous main package. [Comparison to the original implementation](results/separable_padding/validation_original.json)
also found zero refocus/projection mismatches. This equality is measured on the
specified MPS software/hardware combination, not guaranteed across FFT backends.
The suite passed **274 CPU/GPU tests** with two intentional CPU skips for MPS-only
exact-arithmetic checks. Padding modes, nonzero constants, gradients, and
non-power-of-two shapes are covered independently of the large benchmark.

## Dimensionless core and frame reuse

At `a20b088`, all propagation uses `r = wavelength/pixel_pitch` and phase distance
`tau = 2*pi*depth/wavelength`; the dimensional `Hologram` is a conversion wrapper.
The amplitude-only engine removes the uniform carrier and rationalizes the
remaining coefficient. `new_frame(image)` reuses the optical coefficient,
background and window while preparing an independent staged-FFT spectrum.

The [full-resolution comparison](results/dimensionless_validation_full.json)
uses an independent CPU complex128 dimensional propagation of the identical
float32 prepared input. Every cropped pixel is compared; errors are divided by
the peak prepared input amplitude. At 5 mm the maximum error falls from
`7.897e-4` in the prior float32 implementation to `3.300e-5`; at 15 mm it falls
from `1.624e-3` to `3.398e-5`. This is a numerical-accuracy comparison on the
same padded grid, separate from padding-error selection. The [small-image
comparison](results/dimensionless_validation_small.json) also includes negative
propagation distances. Run `validate_dimensionless.py` from its IDE configuration
to reproduce the check. Its recorded wall times are validation metadata, not
repeated-trial benchmark results.

## Protocol

- One seeded float32 noise image, shape `(5000, 4000)`, seed `20261208`.
- Wavelength 532 nm, pixel pitch 1.07 µm, Hann apodization, replicate padding,
  padding factor 1, and next-power-of-two expansion: FFT shape `(16384, 16384)`.
- GPU selected explicitly (CUDA when available, otherwise MPS); a missing GPU
  fails rather than silently switching to CPU. CPU can be requested in config.
- Twelve CPU compute threads and one interop thread, set only by the harness.
- Constructor measured separately; three warmups followed by 30 measured calls.
  No inference-mode change or cached refocused outputs are introduced.
- Refocus trials cycle through ten depths from 5 to 15 mm. Projection trials
  compute all ten depths using `batch_size=1` to bound working memory.
- Resident refocus returns a device tensor and waits for completion. Host
  refocus returns NumPy, including transfer. Projections return a NumPy
  `(height, width, 2)` amplitude/depth array, including final transfer.
- Each backend/operation runs in a fresh process, sequentially. Avoid other
  GPU jobs or compilation while measuring. Raw trials are checkpointed to JSON;
  mean, median, sample deviation, and seeded bootstrap 95% intervals are retained.
  These intervals describe variation within a run, not between machines or runs.

## Reproduce from an IDE

Use the project's Python 3.12.8 environment and install the current source with
`uv sync --locked --extra test`. Edit the configuration blocks at the bottom of
`benchmark_python.py` and `validate_dimensionless.py`, then run those files
separately. The functions can also be called directly:

```python
from benchmarks.benchmark_python import BenchmarkConfig, run_benchmarks
from benchmarks.validate_dimensionless import ValidationConfig, validate

results_directory = "benchmarks/results/current"
validate(ValidationConfig(), output_path=f"{results_directory}/physics_validation.json")
run_benchmarks(BenchmarkConfig(), output_directory=results_directory, backends=("current",))
```

Accuracy validation runs outside timings in isolated worker processes. It
compares every pixel at 0, 5, and 15 mm against independent CPU float64 dimensional
propagation, using the same float32 prepared image for all implementations. The
maximum absolute error is normalized by the peak prepared input; the default
limit is `1e-3`. This check validates refocused amplitudes, not minimum-projection
depth maps. Temporary arrays are removed; metrics and provenance remain.

Current propagation converts requested metre depths to phase distances before
float32 rounding. Projection samples a float32 phase linspace and converts the
selected phase back to metres. Benchmark reports retain requested metre depths,
actual float32 phase samples in order, and dimensional projection-result depths.
Legacy reports instead record dimensional float32 samples. Carrier removal
improves float32 accuracy, so identical float32 sampling or output bits across
these implementations is not assumed.

The historical strict tools `validate_python.py` and `validate_preparation.py`
retain their original dimensional-backend comparisons and now reject the current
phase-based API before launching workers, with a pointer to the physics validator.
The separate forward-preparation timing tool remains available. The example
benchmarks only the current package; omit `backends` to time both implementations.
Constructor fields are individual observations, not averaged setup comparisons.
