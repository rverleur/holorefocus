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
