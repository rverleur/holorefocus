function varargout = holorefocus_python(action, varargin)
%HOLOREFOCUS_PYTHON Persistent MATLAB adapter to the Python benchmark bridge.
%   H = HOLOREFOCUS_PYTHON('create', SINGLE(IMAGE), OPTIONS) constructs one
%   Python Session and returns a uint64 handle. OPTIONS is a scalar struct;
%   OPTIONS.backend defaults to 'python_gpu_optimized'. The other fields are
%   forwarded as JSON configuration to benchmarks.matlab_bridge.Session.
%   Image dimensions are inferred by the Python bridge.
%
%   IMAGE = HOLOREFOCUS_PYTHON('refocus', H, DEPTH) returns a MATLAB single
%   matrix. This includes GPU readback and NumPy-to-MATLAB conversion.
%   HOLOREFOCUS_PYTHON('refocus', H, DEPTH, 'resident') waits for completion
%   but keeps the output in the Python Session, without transferring it here.
%   INFO = HOLOREFOCUS_PYTHON('info', H) returns decoded session metadata.
%   HOLOREFOCUS_PYTHON('destroy', H) closes a session.
%   HOLOREFOCUS_PYTHON('destroy_all') closes all sessions, including on error.
%
%   Configure pyenv and put the repository root on py.sys.path before use.
%   The function is locked while handles exist; explicitly destroy them
%   before clearing it or changing Python environments. Handles also work
%   through holorefocus_python_mex, which forwards to this same registry.
%   Numeric arrays use MATLAB's ndarray conversion, never Python lists.

persistent sessions nextId
if isempty(nextId)
    sessions = containers.Map('KeyType', 'uint64', 'ValueType', 'any');
    nextId = uint64(1);
end

action = text_scalar(action, 'action');
switch action
    case 'create'
        narginchk(2, 3);
        nargoutchk(1, 1);
        image = varargin{1};
        validateattributes(image, {'single'}, ...
            {'real', '2d', 'nonempty', 'nonsparse'}, mfilename, 'image');
        options = struct();
        if numel(varargin) == 2
            options = varargin{2};
        end
        if ~isstruct(options) || ~isscalar(options)
            error('holorefocus:InvalidOptions', 'Options must be a scalar struct.');
        end
        backend = 'python_gpu_optimized';
        if isfield(options, 'backend')
            backend = text_scalar(options.backend, 'backend');
            options = rmfield(options, 'backend');
        end
        if nextId == intmax('uint64')
            error('holorefocus:HandleLimit', 'The session handle range is exhausted.');
        end
        module = py.importlib.import_module('benchmarks.matlab_bridge');
        session = module.Session(backend, image, jsonencode(options));
        handle = nextId;
        try
            sessions(handle) = session;
        catch exception
            session.close();
            rethrow(exception);
        end
        nextId = nextId + uint64(1);
        mlock;
        varargout{1} = handle;

    case 'refocus'
        narginchk(3, 4);
        nargoutchk(0, 1);
        session = get_session(sessions, varargin{1});
        depth = varargin{2};
        validateattributes(depth, {'numeric'}, ...
            {'real', 'scalar', 'finite'}, mfilename, 'depth');
        mode = 'host';
        if numel(varargin) == 3
            mode = text_scalar(varargin{3}, 'output mode');
        end
        switch mode
            case 'host'
                % The conversion preserves matrix axes and returns float32.
                result = single(session.refocus_host(double(depth)));
                if nargout > 0
                    varargout{1} = result;
                end
            case 'resident'
                nargoutchk(0, 0);
                session.refocus_resident(double(depth));
            otherwise
                error('holorefocus:InvalidMode', ...
                    'Output mode must be ''host'' or ''resident''.');
        end

    case 'info'
        narginchk(2, 2);
        nargoutchk(0, 1);
        session = get_session(sessions, varargin{1});
        result = jsondecode(char(session.info_json()));
        if nargout > 0
            varargout{1} = result;
        end

    case 'destroy'
        narginchk(2, 2);
        nargoutchk(0, 0);
        handle = varargin{1};
        session = get_session(sessions, handle);
        remove(sessions, handle);
        if sessions.Count == 0
            munlock;
        end
        session.close();

    case 'destroy_all'
        narginchk(1, 1);
        nargoutchk(0, 0);
        pending = values(sessions);
        sessions = containers.Map('KeyType', 'uint64', 'ValueType', 'any');
        munlock;
        firstError = [];
        for index = 1:numel(pending)
            try
                pending{index}.close();
            catch exception
                if isempty(firstError)
                    firstError = exception;
                end
            end
        end
        if ~isempty(firstError)
            rethrow(firstError);
        end

    otherwise
        error('holorefocus:InvalidAction', ...
            'Action must be create, refocus, info, destroy, or destroy_all.');
end
end

function session = get_session(sessions, handle)
if ~isa(handle, 'uint64') || ~isscalar(handle) || handle == 0 || ...
        ~isKey(sessions, handle)
    error('holorefocus:InvalidHandle', 'Expected a live uint64 session handle.');
end
session = sessions(handle);
end

function value = text_scalar(value, name)
if isstring(value) && isscalar(value) && ~ismissing(value)
    value = char(value);
elseif ~(ischar(value) && isrow(value))
    error('holorefocus:InvalidText', '%s must be a character vector or string scalar.', name);
end
if isempty(value)
    error('holorefocus:InvalidText', '%s must not be empty.', name);
end
end
