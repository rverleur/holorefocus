function report = test_matlab_torch(device)
%TEST_MATLAB_TORCH Tiny numerical/lifetime check; run GPU only when scheduled.
if nargin < 1
    device = 'cpu';
end
environment = pyenv;
assert(strcmp(char(environment.Status), 'NotLoaded'), 'Run in a fresh MATLAB process.');
image = reshape(single(1:80), 8, 10);
options = struct('device', device, 'threads', 1, 'interop_threads', 1, ...
    'padding_factor', 0, 'use_next_power_of_two', false, 'apodization', 'none');
handle = holorefocus_torch_mex('create', image, options);
cleanup = onCleanup(@() holorefocus_torch_mex('destroy', handle));
output = holorefocus_torch_mex('refocus', handle, 0);
assert(isa(output, 'single') && isequal(size(output), size(image)));
maximumError = max(abs(output - image), [], 'all');
assert(maximumError < 1e-4, 'Unexpected zero-depth amplitude or matrix layout.');
info = holorefocus_torch_mex('info', handle);
if strcmp(device, 'gpu')
    holorefocus_torch_mex('refocus', handle, 0.01, 'resident');
end
environment = pyenv;
assert(strcmp(char(environment.Status), 'NotLoaded'), 'Native adapter loaded Python unexpectedly.');
report = struct('device', device, 'maximum_absolute_error', maximumError, ...
    'python_status', char(environment.Status), 'engine_info', info);
clear cleanup;
try
    output = holorefocus_torch_mex('refocus', handle, 0); %#ok<NASGU>
    error('test:MissingError', 'A destroyed handle was accepted.');
catch exception
    assert(strcmp(exception.identifier, 'holorefocus:InvalidInput'));
end
disp(report);
end
