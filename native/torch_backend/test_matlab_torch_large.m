function report = test_matlab_torch_large()
%TEST_MATLAB_TORCH_LARGE Scheduled full-size runtime check, not a benchmark.
% Run in a fresh MATLAB process after build_torch_mex(false). This exercises
% large CPU layout copies that small GPU checks cannot cover.
environment = pyenv;
assert(strcmp(char(environment.Status), 'NotLoaded'));
image = rand(5000, 4000, 'single');
options = struct('device', 'gpu', 'threads', 12, 'interop_threads', 1);
fprintf('Creating full-size LibTorch/MPS session with 12 CPU threads...\n');
handle = holorefocus_torch_mex('create', image, options);
cleanup = onCleanup(@() holorefocus_torch_mex('destroy', handle));
info = holorefocus_torch_mex('info', handle);
disp(info.openmp_libraries);
assert(numel(info.openmp_libraries) == 1, 'More than one OpenMP runtime is loaded.');
assert(startsWith(info.openmp_libraries{1}, matlabroot), 'OpenMP is not MATLAB-owned.');
assert(info.threads == 12);
assert(isequal(info.original_shape, [5000 4000]) && isequal(info.padded_shape, [16384 16384]));
for depth = [0, 0.01]
    output = holorefocus_torch_mex('refocus', handle, depth);
    assert(isa(output, 'single') && isequal(size(output), size(image)));
    assert(all(isfinite(output), 'all'));
    fprintf('Full-size host refocus at %.3g m completed.\n', depth);
    clear output;
end
holorefocus_torch_mex('refocus', handle, 0.015, 'resident');
environment = pyenv;
assert(strcmp(char(environment.Status), 'NotLoaded'));
report = struct('passed', true, 'engine_info', info, ...
    'python_status', char(environment.Status), ...
    'runtime_manifest', jsondecode(fileread(info.runtime_manifest)));
clear cleanup;
clear holorefocus_torch_mex;
fprintf('PASS: full-size native LibTorch/MPS with 12 threads, one MATLAB OpenMP runtime, Python NotLoaded.\n');
end
