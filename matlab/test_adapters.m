function test_adapters()
%TEST_ADAPTERS Validate layout, precision, ownership, and adapter cleanup.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, 'matlab', 'build'));
pyenv(Version=fullfile(root, '.venv', 'bin', 'python'), ExecutionMode='InProcess');
insert(py.sys.path, int32(0), root);
cleanup = onCleanup(@destroy_all);
image = single(reshape(1:77, 7, 11) / 77);
options = struct('wavelength', 532e-9, 'pixel_pitch', 1.07e-6, ...
    'padding_factor', 0.5, 'device', 'gpu', 'threads', 2);
python = holorefocus_python('create', image, options);
rust = holorefocus_mex('create', image, options);
pythonInfo = holorefocus_python('info', python);
rustInfo = holorefocus_mex('info', rust);
assert(isequal(pythonInfo.padded_shape(:), rustInfo.padded_shape(:)));
for depth = [-0.01, 0.0, 0.01]
    direct = holorefocus_python('refocus', python, depth);
    forwarding = holorefocus_python_mex('refocus', python, depth);
    native = holorefocus_mex('refocus', rust, depth);
    assert(isa(native, 'single') && isequal(size(native), size(image)));
    assert(isequal(direct, forwarding), 'Python MEX dispatch changed the result.');
    assert(max(abs(native - direct), [], 'all') < 2e-5, 'Rust/Python adapter numerical mismatch.');
end
snapshot = native;
holorefocus_python_mex('refocus', python, 0.005, 'resident');
holorefocus_mex('refocus', rust, 0.005, 'resident');
assert(isequal(native, snapshot), 'A later call mutated a prior MATLAB result.');
holorefocus_mex('destroy', rust);
must_fail(@() holorefocus_mex('refocus', rust, 0.0));
holorefocus_python_mex('destroy', python);
must_fail(@() holorefocus_python('refocus', python, 0.0));
assert(~mislocked('holorefocus_mex') && ~mislocked('holorefocus_python'));

% Zero-depth impulses expose row/column swaps and boundary-crop errors.
image = zeros(9, 13, 'single');
image(1, 1) = 1; image(1, end) = 0.5; image(end, 1) = 0.25; image(end, end) = 0.75;
options.apodization = 'none';
for device = {'cpu', 'gpu'}
    options.device = device{1};
    native = holorefocus_mex('create', image, options);
    result = holorefocus_mex('refocus', native, 0.0);
    assert(max(abs(result - image), [], 'all') < 1e-6);
    holorefocus_mex('destroy', native);
end
must_fail(@() holorefocus_mex('create', double(image), options));
must_fail(@() holorefocus_python('create', double(image), options));
assert(~mislocked('holorefocus_mex') && ~mislocked('holorefocus_python'));
clear cleanup;
fprintf('MATLAB adapter layout, GPU parity, ownership, and cleanup checks passed.\n');
end

function must_fail(operation)
failed = false;
try
    operation();
catch
    failed = true;
end
assert(failed, 'Invalid adapter input was accepted.');
end

function destroy_all()
holorefocus_mex('destroy_all');
holorefocus_python('destroy_all');
end
