function mexPath = build_torch_mex(rebuildNative)
%BUILD_TORCH_MEX Build the optional native LibTorch adapter on macOS.
%   build_torch_mex() reuses headers/libraries from this project's installed
%   torch package. Python is used by the build helper only; the MEX runtime
%   links native LibTorch and never loads or embeds a Python interpreter.
%   build_torch_mex(false) reuses an already-built native/torch_backend library.
%
%   This prototype's GPU device is Apple MPS. A private LibTorch copy in
%   matlab/build uses this MATLAB release's OpenMP runtime, avoiding a second
%   incompatible runtime. Installed torch/cache files are never modified.
%   Rebuild for another MATLAB release; the runtime manifest records linkage.

if nargin < 1
    rebuildNative = true;
end
validateattributes(rebuildNative, {'logical'}, {'scalar'});
if ~ismac
    error('holorefocus:UnsupportedPlatform', ...
        'This optional build helper currently targets macOS CPU/MPS.');
end
directory = fileparts(mfilename('fullpath'));
project = fileparts(directory);
nativeDirectory = fullfile(project, 'native', 'torch_backend');
buildDirectory = fullfile(directory, 'build');
if mislocked('holorefocus_torch_mex')
    error('holorefocus:LiveHandles', ...
        'Destroy live holorefocus_torch_mex handles before rebuilding.');
end
clear holorefocus_torch_mex
if ~isfolder(buildDirectory)
    mkdir(buildDirectory);
end
executable = fullfile(project, '.venv', 'bin', 'python');
if rebuildNative
    command = shellQuote(executable) + " " + shellQuote(fullfile(nativeDirectory, 'build.py'));
    [status, output] = system(command);
    fprintf('%s', output);
    if status ~= 0
        error('holorefocus:BuildFailed', 'Native LibTorch build failed: %s', output);
    end
end
sourceLibrary = fullfile(nativeDirectory, 'build', 'libholorefocus_torch.dylib');
assert(isfile(sourceLibrary), 'Build the native LibTorch library first.');
manifest = jsondecode(fileread(fullfile(nativeDirectory, 'build', 'build_manifest.json')));
deploymentFlag = ['-mmacosx-version-min=' manifest.macos_deployment_target];
pythonCode = "import os,sys; sys.path.insert(0,os.environ['HOLOREFOCUS_TORCH_PROJECT']); " + ...
    "from native.torch_backend.prepare_matlab_runtime import prepare_matlab_runtime; " + ...
    "prepare_matlab_runtime(os.environ['HOLOREFOCUS_TORCH_MATLAB_ROOT'])";
command = "HOLOREFOCUS_TORCH_PROJECT=" + shellQuote(project) + ...
    " HOLOREFOCUS_TORCH_MATLAB_ROOT=" + shellQuote(matlabroot) + " " + ...
    shellQuote(executable) + " -c " + shellQuote(pythonCode);
[status, output] = system(command);
fprintf('%s', output);
if status ~= 0
    error('holorefocus:BuildFailed', 'MATLAB LibTorch runtime preparation failed: %s', output);
end
mex('-R2018a', '-O', ['-I' nativeDirectory], ...
    '-outdir', buildDirectory, '-output', 'holorefocus_torch_mex', ...
    fullfile(directory, 'holorefocus_torch_mex.cpp'), ...
    ['-L' buildDirectory], '-lholorefocus_torch', ...
    ['CXXFLAGS=$CXXFLAGS -std=c++17 ' deploymentFlag], 'LINKEXPORTCPP=', ...
    ['LDFLAGS=$LDFLAGS ' deploymentFlag ' -Wl,-rpath,@loader_path']);
addpath(directory, buildDirectory);
mexPath = fullfile(buildDirectory, ['holorefocus_torch_mex.' mexext]);
fprintf('Built optional native LibTorch adapter: %s\n', mexPath);
end

function quoted = shellQuote(value)
quoted = "'" + replace(string(value), "'", "'""'""'") + "'";
end
