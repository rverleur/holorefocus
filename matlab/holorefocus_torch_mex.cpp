// MATLAB C MEX entry point for the optional native LibTorch C ABI (no Python runtime).
//
// h = holorefocus_torch_mex('create', single(image), optionsStruct)
// y = holorefocus_torch_mex('refocus', h, depth [, 'host'])
// holorefocus_torch_mex('refocus', h, depth, 'resident')  // GPU compute + wait
// info = holorefocus_torch_mex('info', h)
// holorefocus_torch_mex('destroy', h)
// holorefocus_torch_mex('destroy_all')

#include "mex.h"
#include "holorefocus_torch.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifdef __APPLE__
#include <dlfcn.h>
#include <mach-o/dyld.h>
#endif

namespace {

class MexError : public std::runtime_error {
public:
    MexError(const char* identifier, const std::string& message)
        : std::runtime_error(message), identifier_(identifier) {}
    const char* identifier() const noexcept { return identifier_; }
private:
    const char* identifier_;
};

struct ArrayDeleter {
    void operator()(mxArray* array) const noexcept { if (array) mxDestroyArray(array); }
};
struct MatlabStringDeleter {
    void operator()(char* value) const noexcept { if (value) mxFree(value); }
};
struct EngineDeleter {
    void operator()(HolorefocusTorchEngine* engine) const noexcept {
        if (engine) (void)holorefocus_torch_destroy(engine);
    }
};

using ArrayPtr = std::unique_ptr<mxArray, ArrayDeleter>;
using EnginePtr = std::unique_ptr<HolorefocusTorchEngine, EngineDeleter>;
std::unordered_map<uint64_t, EnginePtr> engines;
// A new load uses a different starting point, reducing accidental reuse of a
// stale MATLAB uint64 handle after all engines are destroyed and MEX is cleared.
uint64_t next_handle = static_cast<uint64_t>(
    std::chrono::steady_clock::now().time_since_epoch().count()) | uint64_t{1};
bool exit_registered = false;

void require(bool condition, const std::string& message) {
    if (!condition) throw MexError("holorefocus:InvalidInput", message);
}

void native_check(int32_t status) {
    if (status == HOLOREFOCUS_TORCH_OK) return;
    const char* detail = holorefocus_torch_last_error();
    throw MexError("holorefocus:NativeError",
        "LibTorch status " + std::to_string(status) + ": " +
        (detail && *detail ? detail : "unspecified native error"));
}

std::string text_value(const mxArray* input, const char* label) {
    ArrayPtr converted;
    const mxArray* characters = input;
    if (mxIsClass(input, "string")) {
        require(mxGetNumberOfElements(input) == 1,
                std::string(label) + " must be a scalar string or character row vector");
        mxArray* argument = const_cast<mxArray*>(input);
        mxArray* output = nullptr;
        ArrayPtr exception(mexCallMATLABWithTrap(1, &output, 1, &argument, "char"));
        converted.reset(output);
        require(!exception && output, std::string("Cannot convert ") + label + " to characters");
        characters = output;
    }
    require(mxIsChar(characters) && mxGetM(characters) <= 1,
            std::string(label) + " must be a scalar string or character row vector");
    std::unique_ptr<char, MatlabStringDeleter> value(mxArrayToUTF8String(characters));
    if (!value) throw std::bad_alloc();
    std::string result(value.get());
    std::transform(result.begin(), result.end(), result.begin(), [](unsigned char character) {
        return character >= 'A' && character <= 'Z' ? char(character + ('a' - 'A')) : char(character);
    });
    return result;
}

double scalar_value(const mxArray* input, const char* label) {
    require(mxIsNumeric(input) && !mxIsComplex(input) && !mxIsSparse(input) &&
            mxGetNumberOfElements(input) == 1,
            std::string(label) + " must be a real numeric scalar");
    const double value = mxGetScalar(input);
    require(std::isfinite(value), std::string(label) + " must be finite");
    return value;
}

float float_value(const mxArray* input, const char* label) {
    const double value = scalar_value(input, label);
    require(std::abs(value) <= std::numeric_limits<float>::max(),
            std::string(label) + " is outside the finite float32 range");
    return static_cast<float>(value);
}

uint32_t boolean_value(const mxArray* input, const char* label) {
    if (mxIsLogical(input)) {
        require(mxGetNumberOfElements(input) == 1,
                std::string(label) + " must be scalar logical or numeric 0/1");
        return mxIsLogicalScalarTrue(input) ? 1u : 0u;
    }
    const double value = scalar_value(input, label);
    require(value == 0.0 || value == 1.0,
            std::string(label) + " must be scalar logical or numeric 0/1");
    return static_cast<uint32_t>(value);
}

HolorefocusTorchConfig configuration(const mxArray* options) {
    HolorefocusTorchConfig config{};
    native_check(holorefocus_torch_config_default(&config));
    if (!options) return config;
    require(mxIsStruct(options) && mxGetNumberOfElements(options) == 1,
            "options must be a scalar struct");
    const std::unordered_set<std::string> allowed = {
        "wavelength", "pixel_pitch", "padding_factor", "use_next_power_of_two",
        "apodization", "padding_mode", "padding_value", "device", "threads",
        "interop_threads", "first_axis", "contiguous_fft"
    };
    for (int index = 0; index < mxGetNumberOfFields(options); ++index) {
        const char* field = mxGetFieldNameByNumber(options, index);
        require(field && allowed.count(field), std::string("Unknown option: ") + (field ? field : ""));
    }
    const mxArray* value = nullptr;
    if ((value = mxGetField(options, 0, "wavelength"))) {
        config.wavelength = scalar_value(value, "wavelength");
        require(config.wavelength > 0, "wavelength must be positive");
    }
    if ((value = mxGetField(options, 0, "pixel_pitch"))) {
        config.pixel_pitch = scalar_value(value, "pixel_pitch");
        require(config.pixel_pitch > 0, "pixel_pitch must be positive");
    }
    if ((value = mxGetField(options, 0, "padding_factor"))) {
        config.padding_factor = scalar_value(value, "padding_factor");
        require(config.padding_factor >= 0, "padding_factor must be non-negative");
    }
    if ((value = mxGetField(options, 0, "use_next_power_of_two"))) {
        config.use_next_power_of_two = boolean_value(value, "use_next_power_of_two");
    }
    if ((value = mxGetField(options, 0, "apodization"))) {
        const std::string name = text_value(value, "apodization");
        require(name == "hann" || name == "none", "apodization must be 'hann' or 'none'");
        config.apodization = name == "hann" ? HOLOREFOCUS_TORCH_APODIZATION_HANN : HOLOREFOCUS_TORCH_APODIZATION_NONE;
    }
    if ((value = mxGetField(options, 0, "padding_mode"))) {
        const std::string name = text_value(value, "padding_mode");
        if (name == "constant") config.padding_mode = HOLOREFOCUS_TORCH_PAD_CONSTANT;
        else if (name == "replicate") config.padding_mode = HOLOREFOCUS_TORCH_PAD_REPLICATE;
        else if (name == "reflect") config.padding_mode = HOLOREFOCUS_TORCH_PAD_REFLECT;
        else if (name == "circular") config.padding_mode = HOLOREFOCUS_TORCH_PAD_CIRCULAR;
        else throw MexError("holorefocus:InvalidInput", "Unsupported padding_mode");
    }
    if ((value = mxGetField(options, 0, "padding_value"))) {
        config.padding_value = float_value(value, "padding_value");
    }
    if ((value = mxGetField(options, 0, "device"))) {
        const std::string name = text_value(value, "device");
        require(name == "cpu" || name == "gpu", "device must be 'cpu' or 'gpu'");
        config.device = name == "gpu" ? HOLOREFOCUS_TORCH_GPU : HOLOREFOCUS_TORCH_CPU;
    }
    if ((value = mxGetField(options, 0, "threads"))) {
        const double threads = scalar_value(value, "threads");
        require(threads >= 0 && threads <= std::numeric_limits<uint32_t>::max() &&
                std::floor(threads) == threads, "threads must be a non-negative uint32-sized integer");
        config.threads = static_cast<uint32_t>(threads);
    }
    if ((value = mxGetField(options, 0, "interop_threads"))) {
        const double threads = scalar_value(value, "interop_threads");
        require(threads >= 0 && threads <= std::numeric_limits<int32_t>::max() &&
                std::floor(threads) == threads, "interop_threads must be a non-negative int32-sized integer");
        config.interop_threads = static_cast<uint32_t>(threads);
    }
    if ((value = mxGetField(options, 0, "first_axis"))) {
        const std::string name = text_value(value, "first_axis");
        require(name == "x" || name == "y", "first_axis must be 'x' or 'y'");
        config.first_axis = name == "y" ? 1u : 0u;
    }
    if ((value = mxGetField(options, 0, "contiguous_fft"))) {
        config.contiguous_fft = boolean_value(value, "contiguous_fft");
    }
    return config;
}

uint64_t handle_value(const mxArray* input) {
    require(mxIsUint64(input) && !mxIsComplex(input) && !mxIsSparse(input) &&
            mxGetNumberOfElements(input) == 1, "handle must be the uint64 scalar returned by create");
    const uint64_t handle = *mxGetUint64s(input);
    require(engines.find(handle) != engines.end(), "Unknown or already destroyed holorefocus handle");
    return handle;
}

HolorefocusTorchInfo engine_info(HolorefocusTorchEngine* engine) {
    HolorefocusTorchInfo info{};
    info.abi_version = HOLOREFOCUS_TORCH_ABI_VERSION;
    info.struct_size = static_cast<uint32_t>(sizeof(info));
    native_check(holorefocus_torch_info(engine, &info));
    return info;
}

void cleanup() noexcept {
    while (!engines.empty()) {
        engines.erase(engines.begin());
        mexUnlock();
    }
}

mxArray* shape_array(size_t height, size_t width) {
    mxArray* value = mxCreateDoubleMatrix(1, 2, mxREAL);
    mxGetDoubles(value)[0] = static_cast<double>(height);
    mxGetDoubles(value)[1] = static_cast<double>(width);
    return value;
}

template <size_t Size>
mxArray* fixed_string(const char (&value)[Size]) {
    const char* end = std::find(value, value + Size, '\0');
    const std::string text(value, end);
    return mxCreateString(text.c_str());
}

mxArray* openmp_libraries() {
    std::vector<std::string> paths;
#ifdef __APPLE__
    for (uint32_t index = 0; index < _dyld_image_count(); ++index) {
        const char* name = _dyld_get_image_name(index);
        if (name && std::string(name).find("libomp.dylib") != std::string::npos)
            paths.emplace_back(name);
    }
#endif
    ArrayPtr output(mxCreateCellMatrix(1, paths.size()));
    for (size_t index = 0; index < paths.size(); ++index)
        mxSetCell(output.get(), index, mxCreateString(paths[index].c_str()));
    return output.release();
}

std::string native_library_path() {
#ifdef __APPLE__
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&holorefocus_torch_info), &info) && info.dli_fname)
        return info.dli_fname;
#endif
    return {};
}

void dispatch(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    require(nrhs >= 1, "First argument must be create, refocus, info, destroy, or destroy_all");
    if (!exit_registered) {
        require(holorefocus_torch_abi_version() == HOLOREFOCUS_TORCH_ABI_VERSION, "LibTorch library C ABI version mismatch");
        mexAtExit(cleanup);
        exit_registered = true;
    }
    const std::string command = text_value(prhs[0], "command");
    if (command == "create") {
        require(nrhs == 2 || nrhs == 3, "create expects an image and optional options struct");
        require(nlhs == 1, "create requires one output for its persistent handle");
        const mxArray* image = prhs[1];
        require(mxIsSingle(image) && !mxIsComplex(image) && !mxIsSparse(image) &&
                mxGetNumberOfDimensions(image) == 2 && mxGetNumberOfElements(image) > 0,
                "image must be a nonempty, real, dense 2-D single array on the MATLAB host");
        const size_t height = mxGetM(image), width = mxGetN(image);
        require(height <= std::numeric_limits<size_t>::max() / width, "Image dimensions overflow size_t");
        const HolorefocusTorchConfig config = configuration(nrhs == 3 ? prhs[2] : nullptr);
        ArrayPtr handle_array(mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL));
        HolorefocusTorchEngine* raw = nullptr;
        const int32_t status = holorefocus_torch_create(mxGetSingles(image), height * width, height, width,
                                                 HOLOREFOCUS_TORCH_COLUMN_MAJOR, &config, &raw);
        EnginePtr owned(raw);
        native_check(status);
        require(raw != nullptr, "LibTorch create returned an empty engine");
        uint64_t handle = next_handle++;
        while (handle == 0 || engines.count(handle)) handle = next_handle++;
        engines.emplace(handle, std::move(owned));
        mexLock();
        *mxGetUint64s(handle_array.get()) = handle;
        plhs[0] = handle_array.release();
        return;
    }
    if (command == "destroy_all") {
        require(nrhs == 1 && nlhs == 0, "destroy_all accepts no additional arguments or outputs");
        cleanup();
        return;
    }
    require(nrhs >= 2, command + " requires an engine handle");
    const uint64_t handle = handle_value(prhs[1]);
    HolorefocusTorchEngine* engine = engines.at(handle).get();
    if (command == "destroy") {
        require(nrhs == 2 && nlhs == 0, "destroy expects one handle and no outputs");
        HolorefocusTorchEngine* released = engines.at(handle).release();
        engines.erase(handle);
        const int32_t status = holorefocus_torch_destroy(released);
        mexUnlock();
        native_check(status);
        return;
    }
    if (command == "info") {
        require(nrhs == 2 && nlhs == 1, "info expects one handle and one output");
        const HolorefocusTorchInfo info = engine_info(engine);
        const char* names[] = {"original_shape", "padded_shape", "threads", "device",
            "backend", "adapter_name", "strategy", "fft_strategy", "crop_strategy",
            "abi_version", "input_layout", "output_layout", "openmp_libraries",
            "native_library_path", "runtime_manifest"};
        ArrayPtr output(mxCreateStructMatrix(1, 1, 15, names));
        mxSetField(output.get(), 0, "original_shape", shape_array(info.height, info.width));
        mxSetField(output.get(), 0, "padded_shape", shape_array(info.padded_height, info.padded_width));
        mxSetField(output.get(), 0, "threads", mxCreateDoubleScalar(info.threads));
        mxSetField(output.get(), 0, "device", mxCreateString(info.device == HOLOREFOCUS_TORCH_GPU ? "gpu" : "cpu"));
        mxSetField(output.get(), 0, "backend", fixed_string(info.backend));
        mxSetField(output.get(), 0, "adapter_name", fixed_string(info.adapter));
        mxSetField(output.get(), 0, "strategy", fixed_string(info.strategy));
        mxSetField(output.get(), 0, "fft_strategy", fixed_string(info.fft_strategy));
        mxSetField(output.get(), 0, "crop_strategy", fixed_string(info.crop_strategy));
        mxSetField(output.get(), 0, "abi_version", mxCreateDoubleScalar(info.abi_version));
        mxSetField(output.get(), 0, "input_layout", mxCreateString("column_major"));
        mxSetField(output.get(), 0, "output_layout", mxCreateString("column_major"));
        mxSetField(output.get(), 0, "openmp_libraries", openmp_libraries());
        const std::string library_path = native_library_path();
        mxSetField(output.get(), 0, "native_library_path", mxCreateString(library_path.c_str()));
        const size_t separator = library_path.find_last_of('/');
        const std::string manifest_path = separator == std::string::npos ? std::string() :
            library_path.substr(0, separator + 1) + "torch_runtime_manifest.json";
        mxSetField(output.get(), 0, "runtime_manifest", mxCreateString(manifest_path.c_str()));
        plhs[0] = output.release();
        return;
    }
    if (command == "refocus") {
        require(nrhs == 3 || nrhs == 4, "refocus expects handle, scalar depth, and optional mode");
        const float depth = float_value(prhs[2], "depth");
        const std::string mode = nrhs == 4 ? text_value(prhs[3], "mode") : "host";
        require(mode == "host" || mode == "resident", "mode must be 'host' or 'resident'");
        if (mode == "resident") {
            require(nlhs == 0, "resident mode performs compute + wait and returns no MATLAB array");
            native_check(holorefocus_torch_refocus_resident_wait(engine, depth));
            return;
        }
        require(nlhs == 1, "host refocus requires one output array");
        const HolorefocusTorchInfo info = engine_info(engine);
        require(info.height > 0 && info.width > 0 &&
                info.height <= std::numeric_limits<size_t>::max() / info.width,
                "Invalid native output dimensions");
        ArrayPtr output(mxCreateUninitNumericMatrix(info.height, info.width, mxSINGLE_CLASS, mxREAL));
        native_check(holorefocus_torch_refocus(engine, depth, mxGetSingles(output.get()),
                                      info.height * info.width, HOLOREFOCUS_TORCH_COLUMN_MAJOR));
        plhs[0] = output.release();
        return;
    }
    throw MexError("holorefocus:InvalidInput", "Unknown command: " + command);
}

} // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    // mexErrMsgIdAndTxt does not unwind C++ frames. Unwind all RAII objects
    // first, then report through stack-only buffers outside the catch blocks.
    char identifier[128] = {};
    char message[4096] = {};
    try {
        dispatch(nlhs, plhs, nrhs, prhs);
        return;
    } catch (const MexError& error) {
        std::snprintf(identifier, sizeof(identifier), "%s", error.identifier());
        std::snprintf(message, sizeof(message), "%s", error.what());
    } catch (const std::bad_alloc&) {
        std::snprintf(identifier, sizeof(identifier), "%s", "holorefocus:OutOfMemory");
        std::snprintf(message, sizeof(message), "%s", "Could not allocate native wrapper memory");
    } catch (const std::exception& error) {
        std::snprintf(identifier, sizeof(identifier), "%s", "holorefocus:WrapperError");
        std::snprintf(message, sizeof(message), "%s", error.what());
    } catch (...) {
        std::snprintf(identifier, sizeof(identifier), "%s", "holorefocus:WrapperError");
        std::snprintf(message, sizeof(message), "%s", "Unknown native wrapper exception");
    }
    mexErrMsgIdAndTxt(identifier, "%s", message);
}
