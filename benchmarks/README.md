# Python refocusing benchmarks

`python_reference/` is a byte-for-byte copy of the five original package files
from commit `acc0272252b207e1ed1d93f392e9afe05da6446c`. Its provenance and hashes
are recorded in `reference_manifest.json` and checked before use. The `current`
backend imports the installed `holorefocus.Hologram` and records the actual
loaded source files, so the measured package can be identified.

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

Use the project's Python 3.12.8 environment and first install the current source
with `uv sync --locked --extra test`. Edit the configuration blocks at the bottom
of `benchmark_python.py` and `validate_python.py`, then run those files separately.
The default benchmark launches all six reference/current × resident/host/projection
cases. The functions can also be called directly:

```python
from benchmarks.benchmark_python import BenchmarkConfig, run_benchmarks
from benchmarks.validate_python import validate

config = BenchmarkConfig()
validate(config)
run_benchmarks(config)
```

Validation runs outside timings in two isolated worker processes. It compares
every pixel at 5, 10, and 15 mm plus a ten-depth minimum projection. Temporary
arrays are removed when validation finishes; only metrics and provenance remain.
Amplitude errors, bitwise equality, and projection-depth mismatches are reported
separately. Depth mismatches fail by default. The validator checks that both
engines received identical inputs, padded dimensions, and float32 depth sequences.

Reports go to `benchmarks/results/`. Current results will be summarized after the
full-resolution validation and all six timing cases complete. Constructor fields
are individual observations, not averaged setup-performance comparisons.
