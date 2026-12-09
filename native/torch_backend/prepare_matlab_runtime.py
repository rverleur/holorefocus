"""Create a MATLAB-local LibTorch runtime using MATLAB's own OpenMP library.

Never patch installed torch libraries: uv may hardlink them to a shared cache.
The native computation library and original Python/ctypes runtime stay intact.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


def _output(*arguments):
    return subprocess.check_output(arguments, text=True)


def _sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _private_copy(source, destination):
    destination.unlink(missing_ok=True)
    # APFS clones keep unchanged data extents shared while allowing safe edits.
    clone = subprocess.run(['/bin/cp', '-c', str(source), str(destination)], capture_output=True)
    if clone.returncode:
        shutil.copy2(source, destination)


def prepare_matlab_runtime(matlab_root, output_directory=None):
    if sys.platform != 'darwin':
        raise RuntimeError('MATLAB LibTorch runtime preparation currently targets macOS')
    source_directory = Path(__file__).resolve().parent
    manifest = json.loads((source_directory / 'build/build_manifest.json').read_text())
    torch_libraries = Path(manifest['torch_directory']) / 'lib'
    matlab_root = Path(matlab_root).resolve()
    matlab_openmp = matlab_root / 'bin/maca64/libomp.dylib'
    if not matlab_openmp.is_file():
        raise RuntimeError(f'MATLAB arm64 OpenMP library is missing: {matlab_openmp}')
    output_directory = Path(output_directory or source_directory.parents[1] / 'matlab/build').resolve()
    runtime_directory = output_directory / 'torch_runtime'
    runtime_directory.mkdir(parents=True, exist_ok=True)

    undefined = _output('/usr/bin/nm', '-u', str(torch_libraries / 'libtorch_cpu.dylib'))
    required = set(re.findall(r'(?m)^\s*((?:___kmpc_|_omp_)\w+)\s*$', undefined))
    exported = _output('/usr/bin/nm', '-arch', 'arm64', '-gU', str(matlab_openmp))
    available = set(re.findall(r'(?m)\s((?:___kmpc_|_omp_)\w+)\s*$', exported))
    missing = sorted(required - available)
    if not required or missing:
        raise RuntimeError(f'MATLAB OpenMP does not satisfy LibTorch imports: {missing}')

    names = ('libtorch.dylib', 'libtorch_cpu.dylib', 'libc10.dylib')
    source_hashes = {name: _sha256(torch_libraries / name) for name in names}
    for name in names:
        _private_copy(torch_libraries / name, runtime_directory / name)
    private_cpu = runtime_directory / 'libtorch_cpu.dylib'
    dependencies = _output('/usr/bin/otool', '-L', str(private_cpu))
    openmp_dependencies = re.findall(r'(?m)^\s*(\S*libomp\.dylib)\s+\(', dependencies)
    if len(openmp_dependencies) != 1:
        raise RuntimeError('Expected exactly one LibTorch CPU OpenMP dependency')
    subprocess.run(['/usr/bin/install_name_tool', '-change', openmp_dependencies[0],
                    str(matlab_openmp), str(private_cpu)], check=True)

    native_source = Path(manifest['library'])
    native_destination = output_directory / native_source.name
    _private_copy(native_source, native_destination)
    native_dependencies = _output('/usr/bin/otool', '-L', str(native_destination))
    for name in names:
        original = '@rpath/' + name
        if original not in native_dependencies:
            raise RuntimeError(f'Unexpected native LibTorch dependency: {name}')
        subprocess.run(['/usr/bin/install_name_tool', '-change', original,
                        '@loader_path/torch_runtime/' + name, str(native_destination)], check=True)
    # Mach-O load-command changes invalidate the original ad-hoc signatures.
    for library in (private_cpu, native_destination):
        subprocess.run(['/usr/bin/codesign', '--force', '--sign', '-', str(library)], check=True)
    for library in (native_destination, *(runtime_directory / name for name in names)):
        subprocess.run(['/usr/bin/codesign', '--verify', str(library)], check=True)
    if source_hashes != {name: _sha256(torch_libraries / name) for name in names}:
        raise RuntimeError('Installed LibTorch changed unexpectedly during private runtime preparation')

    report = {
        'matlab_root': str(matlab_root),
        'matlab_openmp_library': str(matlab_openmp),
        'matlab_openmp_sha256': _sha256(matlab_openmp),
        'matlab_openmp_dependencies': _output('/usr/bin/otool', '-L', str(matlab_openmp)),
        'required_openmp_symbols': sorted(required),
        'missing_openmp_symbols': missing,
        'source_torch_directory': str(torch_libraries),
        'source_library_sha256': source_hashes,
        'private_library_sha256': {name: _sha256(runtime_directory / name) for name in names},
        'native_library_sha256': _sha256(native_destination),
        'native_dependencies': _output('/usr/bin/otool', '-L', str(native_destination)),
        'private_cpu_dependencies': _output('/usr/bin/otool', '-L', str(private_cpu)),
        'source_libraries_modified': False,
        'duplicate_openmp_override_set': False,
        'codesign': 'ad-hoc signing after install-name changes; all signatures verified',
    }
    (output_directory / 'torch_runtime_manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Prepared private MATLAB LibTorch runtime with {matlab_openmp}', flush=True)
    return native_destination


if __name__ == '__main__':
    matlab_root = Path('/Applications/MATLAB_R2025b.app')
    prepare_matlab_runtime(matlab_root)
