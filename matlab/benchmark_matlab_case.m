function report = benchmark_matlab_case(requestPath)
%BENCHMARK_MATLAB_CASE One isolated MATLAB benchmark, configured by JSON.
% Edit benchmarks/benchmark_matlab.py's main block to run the comparison.

request = jsondecode(fileread(requestPath));
config = request.config;
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root, 'matlab', 'build'));
report = struct('status', 'preparing', 'backend', request.backend, ...
    'output_mode', request.output_mode, 'config', config, ...
    'matlab_version', version, 'computer', computer, ...
    'mex_extension', mexext, 'measurements', [], 'warmups', []);
write_report(request.output_path, report);
try
    file = fopen(request.input_path, 'r', 'ieee-le');
    assert(file >= 0, 'Unable to open benchmark image.');
    fileCleanup = onCleanup(@() fclose(file));
    [image, count] = fread(file, [config.height, config.width], '*single');
    assert(count == config.height * config.width, 'Truncated benchmark image.');
    assert(isempty(fread(file, 1, '*uint8')), 'Unexpected trailing benchmark image bytes.');
    check_output(image, [config.height, config.width]);
    clear fileCleanup;
    % Export MATLAB's actual row-major input bytes for the Python runner to
    % hash independently. This also works when MATLAB has no JVM configured.
    report.input_check_filename = sprintf('%s_%s_input.bin', request.backend, request.output_mode);
    file = fopen(fullfile(request.validation_directory, report.input_check_filename), 'w', 'ieee-le');
    assert(file >= 0, 'Unable to write input verification bytes.');
    fileCleanup = onCleanup(@() fclose(file));
    count = fwrite(file, image.', 'single');
    assert(count == numel(image), 'Incomplete input verification output.');
    clear fileCleanup;

    options = struct('wavelength', config.wavelength, 'pixel_pitch', config.pixel_pitch, ...
        'padding_factor', config.padding_factor, 'use_next_power_of_two', config.use_next_power_of_two, ...
        'apodization', config.apodization, 'padding_mode', config.padding_mode, ...
        'padding_value', config.padding_value, 'device', 'gpu', 'threads', config.threads);
    switch request.backend
        case 'matlab_python'
            adapter = @holorefocus_python;
        case 'matlab_python_mex'
            adapter = @holorefocus_python_mex;
        case 'matlab_rust_mex'
            adapter = @holorefocus_mex;
        case 'matlab_libtorch_mex'
            adapter = @holorefocus_torch_mex;
            options.interop_threads = config.interop_threads;
        otherwise
            error('holorefocus:backend', 'Unknown MATLAB benchmark backend.');
    end
    if startsWith(request.backend, 'matlab_python')
        environment = pyenv(Version=request.python_executable, ExecutionMode=request.python_mode);
        insert(py.sys.path, int32(0), root);
        options.backend = 'python_gpu_optimized';
        options.interop_threads = config.interop_threads;
        report.python_mode = char(environment.ExecutionMode);
        report.python_version = char(py.sys.version);
    end
    report.status = 'constructing';
    write_report(request.output_path, report);
    started = tic;
    engine = adapter('create', image, options);
    report.constructor_seconds = toc(started);
    engineCleanup = onCleanup(@() adapter('destroy', engine));
    report.engine_info = adapter('info', engine);
    report.padded_shape = double(report.engine_info.padded_shape(:).');
    report.original_shape = double(report.engine_info.original_shape(:).');
    assert(isequal(report.original_shape, [config.height, config.width]), ...
        'Engine original shape differs from the input.');
    if isfield(request, 'expected_padded_shape') && ~isempty(request.expected_padded_shape)
        assert(isequal(report.padded_shape, double(request.expected_padded_shape(:).')), ...
            'Engine padded shape differs from the Python reference.');
    end
    if ismember(request.backend, {'matlab_rust_mex', 'matlab_libtorch_mex'})
        environment = pyenv;
        report.python_environment_status = char(environment.Status);
    end
    report.timing_scope = 'MATLAB call including adapter dispatch and completed GPU work';
    if strcmp(request.output_mode, 'host')
        report.timing_scope = [report.timing_scope, ', readback, and usable MATLAB single output'];
    else
        report.timing_scope = [report.timing_scope, '; image stays in backend, not a MATLAB gpuArray'];
    end
    for phase = {'warmups', 'measurements'}
        key = phase{1};
        if strcmp(key, 'warmups'), trials = config.warmup_trials; else, trials = config.trials; end
        report.status = key;
        for trial = 1:trials
            depth = request.depths_m(mod(trial - 1, numel(request.depths_m)) + 1);
            started = tic;
            if strcmp(request.output_mode, 'host')
                output = adapter('refocus', engine, depth);
            else
                adapter('refocus', engine, depth, 'resident');
            end
            seconds = toc(started);
            if strcmp(request.output_mode, 'host')
                check_output(output, size(image));
                clear output;
            end
            row = struct('trial', trial, 'depth_m', depth, 'seconds', seconds);
            report.(key) = [report.(key); row]; %#ok<AGROW>
            write_report(request.output_path, report);
        end
    end
    times = [report.measurements.seconds];
    report.summary = struct('trials', numel(times), 'mean_seconds', mean(times), ...
        'median_seconds', median(times), 'sample_stddev_seconds', std(times));
    report.validation_outputs = [];
    for index = 1:numel(request.validation_depths_m)
        depth = request.validation_depths_m(index);
        output = adapter('refocus', engine, depth);
        check_output(output, size(image));
        filename = sprintf('%s_%s_%d.bin', request.backend, request.output_mode, index);
        path = fullfile(request.validation_directory, filename);
        file = fopen(path, 'w', 'ieee-le');
        assert(file >= 0, 'Unable to create validation output.');
        fileCleanup = onCleanup(@() fclose(file));
        count = fwrite(file, output, 'single');
        assert(count == numel(image), 'Incomplete validation output.');
        clear fileCleanup output;
        report.validation_outputs = [report.validation_outputs; ...
            struct('depth_m', depth, 'filename', filename)]; %#ok<AGROW>
    end
    clear engineCleanup;
    report.status = 'complete';
    write_report(request.output_path, report);
    fprintf('%s %s: mean %.3f ms (%d trials)\n', request.backend, request.output_mode, ...
        report.summary.mean_seconds * 1000, numel(times));
catch failure
    report.status = 'failed';
    report.error = getReport(failure, 'extended', 'hyperlinks', 'off');
    write_report(request.output_path, report);
    rethrow(failure);
end
end

function check_output(output, expectedSize)
assert(isa(output, 'single') && isreal(output) && isequal(size(output), expectedSize), ...
    'Output must be a real single matrix with the expected shape.');
assert(all(isfinite(output), 'all'), 'Output contains nonfinite values.');
end

function write_report(path, report)
temporary = [path, '.tmp'];
file = fopen(temporary, 'w');
assert(file >= 0, 'Unable to write MATLAB benchmark report.');
cleanup = onCleanup(@() fclose(file));
fprintf(file, '%s\n', jsonencode(report, PrettyPrint=true));
clear cleanup;
movefile(temporary, path, 'f');
end
