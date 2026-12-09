function mexPath = build_mex(rebuildRust)
%BUILD_MEX Build the standalone Rust library and its native MATLAB adapter.
%   build_mex() builds release Rust without the optional Python feature, then
%   compiles holorefocus_mex using the installed MATLAB C++ compiler.
%   build_mex(false) reuses target/native/release's native library.
%
%   The library is copied beside the MEX with a loader-relative search path.
%   MATLAB receives column-major single output directly through the C ABI.
%   Destroy all live holorefocus_mex handles before rebuilding this adapter.

if nargin < 1
    rebuildRust = true;
end
validateattributes(rebuildRust, {'logical'}, {'scalar'});
matlabDirectory = fileparts(mfilename('fullpath'));
projectDirectory = fileparts(matlabDirectory);
buildDirectory = fullfile(matlabDirectory, 'build');
targetDirectory = fullfile(projectDirectory, 'target', 'native');
releaseDirectory = fullfile(targetDirectory, 'release');
sourceFile = fullfile(matlabDirectory, 'holorefocus_mex.cpp');
includeDirectory = fullfile(projectDirectory, 'rust', 'include');
mexPath = fullfile(buildDirectory, ['holorefocus_mex.' mexext]);

if mislocked('holorefocus_mex')
    error('holorefocus:LiveHandles', ...
        'Destroy live native handles with holorefocus_mex(''destroy_all'') before rebuilding.');
end
clear holorefocus_mex
if ~isfolder(buildDirectory)
    mkdir(buildDirectory);
end

if rebuildRust
    cargoExecutable = 'cargo';
    cargoHome = getenv('CARGO_HOME');
    if isempty(cargoHome)
        if ispc
            cargoHome = fullfile(getenv('USERPROFILE'), '.cargo');
        else
            cargoHome = fullfile(getenv('HOME'), '.cargo');
        end
    end
    if ispc
        cargoCandidate = fullfile(cargoHome, 'bin', 'cargo.exe');
    else
        cargoCandidate = fullfile(cargoHome, 'bin', 'cargo');
    end
    if isfile(cargoCandidate)
        cargoExecutable = cargoCandidate;
    end
    command = shellQuote(cargoExecutable) + ...
        " build --release --no-default-features --manifest-path " + ...
        shellQuote(fullfile(projectDirectory, 'Cargo.toml')) + ...
        " --target-dir " + shellQuote(targetDirectory);
    runChecked(command, 'Rust release build');
end

commonArguments = {'-R2018a', '-O', ['-I' includeDirectory], ...
    '-outdir', buildDirectory, '-output', 'holorefocus_mex', sourceFile};
if ismac
    sourceLibrary = fullfile(releaseDirectory, 'lib_rust.dylib');
    runtimeLibrary = fullfile(buildDirectory, 'libholorefocus_capi.dylib');
    assertLibrary(sourceLibrary);
    copyfile(sourceLibrary, runtimeLibrary, 'f');
    assertNoPythonSymbols(runtimeLibrary);
    runChecked("/usr/bin/install_name_tool -id @rpath/libholorefocus_capi.dylib " + ...
        shellQuote(runtimeLibrary), 'Native library install name');
    % Editing a Mach-O install name invalidates its previous ad-hoc signature.
    runChecked("/usr/bin/codesign --force --sign - " + shellQuote(runtimeLibrary), ...
        'Native library ad-hoc signing');
    % This C++ implementation uses the traditional C MEX entry point. Disable
    % the newer C++ MEX API export list selected by macOS clang++ defaults.
    mex(commonArguments{:}, ['-L' buildDirectory], '-lholorefocus_capi', ...
        'CXXFLAGS=$CXXFLAGS -std=c++17', ...
        'LINKEXPORTCPP=', ...
        'LDFLAGS=$LDFLAGS -Wl,-rpath,@loader_path');
elseif isunix
    sourceLibrary = fullfile(releaseDirectory, 'lib_rust.so');
    runtimeLibrary = fullfile(buildDirectory, 'libholorefocus_capi.so');
    assertLibrary(sourceLibrary);
    copyfile(sourceLibrary, runtimeLibrary, 'f');
    assertNoPythonSymbols(runtimeLibrary);
    mex(commonArguments{:}, ['-L' buildDirectory], '-lholorefocus_capi', ...
        'CXXFLAGS=$CXXFLAGS -std=c++17', ...
        "LDFLAGS=$LDFLAGS -Wl,-rpath,'$ORIGIN'");
elseif ispc
    sourceLibrary = fullfile(releaseDirectory, '_rust.dll');
    importLibrary = fullfile(releaseDirectory, '_rust.dll.lib');
    assertLibrary(sourceLibrary);
    assertLibrary(importLibrary);
    copyfile(sourceLibrary, fullfile(buildDirectory, '_rust.dll'), 'f');
    mex(commonArguments{:}, importLibrary, 'COMPFLAGS=$COMPFLAGS /std:c++17');
    % The DLL must also be discoverable when the adapter is loaded later.
    setenv('PATH', [buildDirectory pathsep getenv('PATH')]);
else
    error('holorefocus:UnsupportedPlatform', 'Unsupported MATLAB host platform.');
end
addpath(buildDirectory);
fprintf('Built native Rust adapter: %s\n', mexPath);
end

function assertNoPythonSymbols(path)
[status, symbols] = system("/usr/bin/nm -u " + shellQuote(path));
if status ~= 0
    error('holorefocus:LibraryInspectionFailed', 'Could not inspect native library: %s', symbols);
end
if ~isempty(regexp(symbols, '(?m)(?:^|\s)_*Py[A-Za-z_]', 'once'))
    error('holorefocus:PythonLinkedLibrary', ...
        'The native library references Python API symbols. Rebuild using build_mex(true).');
end
end

function assertLibrary(path)
if ~isfile(path)
    error('holorefocus:MissingNativeLibrary', ...
        'Native library missing: %s. Run build_mex(true) first.', path);
end
end

function runChecked(command, label)
[status, output] = system(command);
if ~isempty(output)
    fprintf('%s', output);
end
if status ~= 0
    error('holorefocus:BuildFailed', '%s failed (status %d).\n%s', label, status, output);
end
end

function quoted = shellQuote(value)
value = string(value);
if ispc
    if contains(value, '"')
        error('holorefocus:InvalidPath', 'Windows build paths must not contain double quotes.');
    end
    quoted = '"' + value + '"';
else
    quoted = "'" + replace(value, "'", "'""'""'") + "'";
end
end
