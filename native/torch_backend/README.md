# Optional native LibTorch backend

This prototype calls ATen/LibTorch directly from C++, behind its own C ABI.
Both the NumPy/ctypes adapter and MATLAB MEX use that library. It does not
embed Python or link `libtorch_python`; it still depends on native LibTorch.
It is separate from the Rust/wgpu backend and does not replace it.

The implemented operation is scalar-depth refocusing on CPU or Apple MPS.
It preserves the frozen Python reference's float32 clipping, Hann window,
two-stage padding, FFT preparation and complex Rayleigh–Sommerfeld kernel.
The inverse transform uses the optimized exact spatial crop between two
one-dimensional inverse FFTs, with both axes normalized. Options select x/y
first and strided/contiguous transforms. Background frames, depth stacks,
projection, CUDA, and queued independent result handles are not exposed here.

Build from the project environment with
`.venv/bin/python native/torch_backend/build.py`, or run `build_torch_mex()`
from MATLAB after adding the repository's `matlab` directory to its path.
`build_torch_mex(false)` reuses the native library. The macOS helper reads the
installed LibTorch deployment requirement and applies it to both artifacts.
The current local LibTorch 2.15.0 requires macOS 14 or newer.

The helper uses Python only to locate installed development files and invoke
the compiler. The direct ctypes library points to that installation, so
rebuild it after moving the torch distribution. The MATLAB build prepares a
private LibTorch runtime as described below. This is a local prototype, not a
self-contained redistributable package. `CMakeLists.txt` provides a separate
conventional LibTorch build entry point; other platforms have not been verified.

```python
from native.torch_backend.ctypes_backend import Session

with Session(image, device="gpu", threads=12, interop_threads=1) as session:
    amplitude = session.refocus_host(0.01)  # NumPy float32; includes readback
    session.refocus_resident(0.01)          # waits, retains native GPU output
```

```matlab
h = holorefocus_torch_mex('create', single(image), struct('device', 'gpu'));
cleanup = onCleanup(@() holorefocus_torch_mex('destroy', h));
amplitude = holorefocus_torch_mex('refocus', h, 0.01);
holorefocus_torch_mex('refocus', h, 0.01, 'resident');
info = holorefocus_torch_mex('info', h);
```

The C header documents buffer ownership, layouts, status handling and ABI
checks. Thread settings are process-wide; all engine instances must request
the same settings. Constructors prepare/upload and synchronize but do not
perform the Python class's initial zero-depth refocus. Compare warmed calls;
constructor times cover different work.

`python -m native.torch_backend.validate` checks small CPU results against the
frozen Python reference. Call `validate("gpu")` explicitly for scheduled MPS
checks. `test_matlab_torch('cpu')` / `test_matlab_torch('gpu')` check the native
MATLAB path in a fresh MATLAB process and assert Python remains `NotLoaded`.
Local checks covered 32×48 images, both axes, both FFT layouts, all four
padding modes, row/column storage, and three depths; full-size results must be
validated and benchmarked separately.

## MATLAB OpenMP integration

The initial MEX worked on small arrays but failed during full-size construction
with `OMP Error #179: pthread_mutex_init failed` on MATLAB R2025b / Apple silicon.
Large ATen host copies activated the torch distribution's bundled OpenMP runtime
alongside MATLAB's runtime. This is an actual runtime incompatibility; reducing
thread counts or permitting duplicate runtimes does not establish a safe fix.

`build_torch_mex` now invokes `prepare_matlab_runtime.py`. It verifies that
MATLAB's arm64 OpenMP library exports every OpenMP symbol imported by LibTorch,
then makes private copies of `libtorch`, `libtorch_cpu`, and `libc10` under
ignored `matlab/build/torch_runtime`. It uses APFS clones when available. Only
these private libraries and the private adapter have their Mach-O dependency
paths rewritten; installed torch files and uv's shared cache remain unchanged.
The modified binaries are ad-hoc signed and all signatures are verified.

The MATLAB adapter now loads `matlabroot/bin/maca64/libomp.dylib`. Rebuild this
adapter for each MATLAB release. No `KMP_DUPLICATE_LIB_OK` override is set and
the configured 12 CPU threads are retained. Native FFT/propagation code is
unchanged. `matlab/build/torch_runtime_manifest.json` records runtime paths,
OpenMP dependency versions, required symbols, and original/private hashes;
MEX `info` reports the loaded OpenMP libraries and manifest path.

`test_matlab_torch_large()` checks a 5000×4000 image with a 16384² padded FFT,
12 threads, host and resident outputs, and clean destruction/unloading. The
fixed build passed this check with exactly one MATLAB-owned OpenMP library
loaded and Python still `NotLoaded`. Run it in a fresh MATLAB process and
outside other performance jobs. Full-resolution cross-backend numerical
validation remains separate from this runtime smoke check.

MathWorks recommends using MATLAB's own OpenMP implementation for MEX files:
[OpenMP in MATLAB MEX files](https://www.mathworks.com/matlabcentral/answers/237411-can-i-make-use-of-openmp-in-my-matlab-mex-files).

API references: [LibTorch installation](https://docs.pytorch.org/cppdocs/installing.html),
[C++ FFT API](https://docs.pytorch.org/cppdocs/api/namespace_torch__fft.html).
