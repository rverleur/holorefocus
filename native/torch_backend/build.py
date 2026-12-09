"""Build the optional LibTorch C ABI from installed native libraries, in an IDE.

Python is used only to locate the installed development files and invoke clang.
The resulting library does not link libtorch_python or embed CPython.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys


def build(torch_directory=None, output_directory=None, compiler="/usr/bin/clang++"):
    if sys.platform != "darwin":
        raise RuntimeError("This prototype build helper targets macOS; use CMakeLists.txt for other CPU hosts")
    source_directory = Path(__file__).resolve().parent
    if torch_directory is None:
        spec = importlib.util.find_spec("torch")
        if spec is None or spec.origin is None:
            raise RuntimeError("Install a compatible PyTorch/LibTorch distribution before building")
        torch_directory = Path(spec.origin).parent
    torch_directory = Path(torch_directory).resolve()
    output_directory = Path(output_directory or source_directory / "build").resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    library_directory = torch_directory / "lib"
    minimum_versions = []
    for name in ("libtorch.dylib", "libtorch_cpu.dylib", "libc10.dylib"):
        load_commands = subprocess.check_output(["/usr/bin/otool", "-l", str(library_directory / name)], text=True)
        minimum_versions.extend(re.findall(r"(?m)^\s*minos\s+([0-9.]+)", load_commands))
    if not minimum_versions:
        raise RuntimeError("Cannot determine the installed LibTorch macOS deployment target")
    deployment_target = max(minimum_versions, key=lambda version: tuple(map(int, version.split('.'))))
    output = output_directory / "libholorefocus_torch.dylib"
    command = [
        compiler, "-std=c++20", "-O3", "-DNDEBUG", "-fvisibility=hidden", "-dynamiclib",
        f"-mmacosx-version-min={deployment_target}",
        "-I", str(torch_directory / "include"),
        "-I", str(torch_directory / "include/torch/csrc/api/include"),
        str(source_directory / "holorefocus_torch.cpp"),
        "-L", str(library_directory), "-ltorch", "-ltorch_cpu", "-lc10",
        f"-Wl,-rpath,{library_directory}",
        "-Wl,-headerpad_max_install_names",
        "-Wl,-install_name,@rpath/libholorefocus_torch.dylib",
        "-o", str(output),
    ]
    subprocess.run(command, check=True)
    dependencies = subprocess.check_output(["/usr/bin/otool", "-L", str(output)], text=True)
    if "libtorch_python" in dependencies or "libpython" in dependencies.lower():
        raise RuntimeError("Unexpected Python runtime dependency in native library")
    undefined = subprocess.check_output(["/usr/bin/nm", "-u", str(output)], text=True)
    if any(line.strip().startswith("_Py") for line in undefined.splitlines()):
        raise RuntimeError("Unexpected Python API symbol in native library")
    metadata = {
        "torch_directory": str(torch_directory), "library": str(output),
        "compiler_command": command, "dependencies": dependencies,
        "python_runtime_linked": False,
        "macos_deployment_target": deployment_target,
    }
    (output_directory / "build_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Built native LibTorch adapter: {output}", flush=True)
    return output


if __name__ == "__main__":
    # Optional overrides for your IDE. No runtime or dependency downloads.
    torch_directory = None
    output_directory = None
    build(torch_directory, output_directory)
