function mexPath = build_torch_mex(rebuildNative)
%BUILD_TORCH_MEX Build the optional native LibTorch adapter on macOS.
%   build_torch_mex() reuses headers/libraries from this project's installed
%   torch package. Python is used by the build helper only; the MEX runtime
%   links native LibTorch and never loads or embeds a Python interpreter.
%   build_torch_mex(false) reuses an already-built native/torch_backend library.
%
%   This prototype's GPU device is Apple MPS. Its runtime library search path
%   points to the installed torch libraries; rebuild after moving that install.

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
if rebuildNative
    executable = fullfile(project, '.venv', 'bin', 'python');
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
copyfile(sourceLibrary, fullfile(buildDirectory, 'libholorefocus_torch.dylib'), 'f');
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
