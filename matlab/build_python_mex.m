function output = build_python_mex()
%BUILD_PYTHON_MEX Compile the optional MATLAB-to-Python forwarding MEX.
%   OUTPUT = BUILD_PYTHON_MEX() builds into matlab/build and adds the helper
%   and build directories to this MATLAB session's path. Configure a C
%   compiler with mex -setup C if MATLAB has not selected one yet.
%
%   This MEX calls holorefocus_python.m; it does not compile Python or remove
%   Python interop costs. Compare it with calling holorefocus_python directly.

directory = fileparts(mfilename('fullpath'));
buildDirectory = fullfile(directory, 'build');
if ~isfolder(buildDirectory)
    [ok, message] = mkdir(buildDirectory);
    if ~ok
        error('holorefocus:BuildDirectory', '%s', message);
    end
end
mex('-R2018a', '-outdir', buildDirectory, ...
    '-output', 'holorefocus_python_mex', ...
    fullfile(directory, 'holorefocus_python_mex.c'));
addpath(directory, buildDirectory);
output = fullfile(buildDirectory, ['holorefocus_python_mex.' mexext]);
end
